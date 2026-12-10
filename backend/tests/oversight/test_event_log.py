"""The audit trail."""

from __future__ import annotations

import sqlite3

import pytest

from hadir.oversight.projections.ledger import build_ledger
from hadir.scheduling.domain.slot_types import SlotType
from hadir.shared.events import (
    Actor,
    Ctx,
    Event,
    EventBus,
    EventType,
    InMemoryEventLog,
    SqliteEventLog,
    events_of,
)
from tests.builders import NOW
from tests.world import World


@pytest.fixture
def database():
    connection = sqlite3.connect(":memory:")
    yield connection
    connection.close()


def sample_event(**payload) -> Event:
    return Event(
        type=EventType.SLOT_FREED,
        actor=Actor.AGENT,
        occurred_at=NOW,
        payload=payload or {"slot_id": "slt-1", "value": 800},
        conversation_id="cnv-1",
        run_id="run-1",
    )


def test_events_survive_a_round_trip_through_sqlite(database):
    log = SqliteEventLog(database)
    first, second = sample_event(), sample_event(slot_id="slt-2", value=350)

    log.append(first)
    log.append(second)

    assert log.all() == [first, second]
    assert SqliteEventLog(database).all() == [first, second]  # a second reader sees the same


def test_the_event_log_cannot_be_rewritten(database):
    log = SqliteEventLog(database)
    log.append(sample_event())

    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        database.execute("UPDATE events SET actor = 'coordinator'")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        database.execute("DELETE FROM events")
    assert not hasattr(log, "update") and not hasattr(log, "delete")
    assert len(log.all()) == 1


def test_the_same_event_cannot_be_logged_twice(database):
    log = SqliteEventLog(database)
    event = sample_event()
    log.append(event)
    with pytest.raises(sqlite3.IntegrityError):
        log.append(event)


def test_event_payloads_must_be_plain_data():
    with pytest.raises(TypeError):
        InMemoryEventLog().append(sample_event(when=NOW))


def test_the_bus_logs_before_it_notifies(clock):
    log = InMemoryEventLog()
    bus = EventBus(log, clock)
    seen: list[int] = []
    bus.subscribe(lambda event: seen.append(len(log.all())), EventType.SLOT_FREED)
    bus.subscribe(lambda event: seen.append(-1), EventType.OFFER_MADE)

    event = bus.emit(EventType.SLOT_FREED, Ctx(Actor.SYSTEM, run_id="run-1"), slot_id="slt-1")

    assert seen == [1]
    assert event.occurred_at == clock.now() and event.run_id == "run-1"


def run_a_reschedule(world: World) -> None:
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    tools = world.core.outreach_tools
    slot_id = tools.find_alternatives(conversation.id)["alternatives"][0]["slot_id"]
    world.next_turn(conversation)  # the list goes out and the patient picks a time
    tools.hold_slot(conversation.id, slot_id)
    tools.reschedule(conversation.id, slot_id)
    tools.record_reason(conversation.id, "WORK_CONFLICT")
    tools.escalate(conversation.id, "CLINICAL_QUESTION", "asked about a medicine", "nurse call")
    tools.end_conversation(conversation.id, "RESCHEDULED")


def test_every_change_leaves_an_event_with_an_actor(world: World):
    run_a_reschedule(world)
    log = world.core.log

    for event_type, actor in [
        (EventType.OUTREACH_STARTED, Actor.SYSTEM),
        (EventType.IDENTITY_VERIFIED, Actor.PATIENT),
        (EventType.DETAILS_DISCLOSED, Actor.AGENT),
        (EventType.SLOT_HELD, Actor.AGENT),
        (EventType.APPOINTMENT_RESCHEDULED, Actor.AGENT),
        (EventType.SLOT_FREED, Actor.AGENT),
        (EventType.OFFER_MADE, Actor.SYSTEM),
        (EventType.REASON_RECORDED, Actor.AGENT),
        (EventType.ESCALATION_RAISED, Actor.AGENT),
        (EventType.OUTREACH_COMPLETED, Actor.AGENT),
    ]:
        found = events_of(log, event_type)
        assert found, event_type
        assert found[0].actor is actor, event_type
    assert all(isinstance(event.actor, Actor) for event in log.all())
    booked = events_of(log, EventType.APPOINTMENT_RESCHEDULED)[0]
    assert booked.conversation_id is not None and booked.run_id == "run-test"


def test_the_ledger_is_a_pure_function_of_the_log(world: World, database):
    world.core.prepare_run(world.data.clinic_date, "run-test")
    run_a_reschedule(world)
    events = world.core.log.all()

    replayed = SqliteEventLog(database)
    for event in events:
        replayed.append(event)

    assert build_ledger(replayed.all(), world.core.config) == world.core.ledger()
    assert world.core.ledger("run-test").rescheduled == 1
    assert world.core.ledger("some-other-run").at_risk == 0
