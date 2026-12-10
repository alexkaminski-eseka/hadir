"""A clinic kept in a file is the same clinic when it is opened again."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from hadir import seeding
from hadir.core import Core, build_core
from hadir.engagement.domain.conversation import ConversationStatus, IdentityState, Outcome
from hadir.engagement.domain.transcript import Role
from hadir.oversight.projections.grid import CardState
from hadir.risk.adapters.local_lr import LocalLogisticScorer
from hadir.scheduling.domain.appointment import AppointmentStatus
from hadir.scheduling.domain.slot import SlotState
from hadir.scheduling.domain.slot_types import SlotType
from hadir.shared.clock import FakeClock
from hadir.shared.errors import ConversationNotActive, RuleViolation
from hadir.shared.events import Actor, Ctx, EventType, events_of
from hadir.shared.store import ClinicFile
from tests.builders import CLINIC_DAY, NOW
from tests.world import FIXTURE_MODEL, WRONG_DOB, World, make_world


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "clinic.db"


def kept_in(path: Path) -> World:
    """The clinic of the other tests, kept in a file."""
    clock = FakeClock(NOW)
    core = build_core(
        clock=clock,
        scorer=LocalLogisticScorer.from_file(clock, FIXTURE_MODEL),
        store=ClinicFile(path),
    )
    data = seeding.generate(CLINIC_DAY, booked_at=NOW)
    seeding.load(core, data)
    return World(core=core, data=data, clock=clock)


def opened_again(path: Path, before: World) -> World:
    clock = FakeClock(before.clock.now())
    core = build_core(
        clock=clock,
        scorer=LocalLogisticScorer.from_file(clock, FIXTURE_MODEL),
        store=ClinicFile(path),
    )
    seeding.restore(core, before.data)
    return World(core=core, data=before.data, clock=clock)


def everything(core: Core, day: date = CLINIC_DAY) -> dict:
    return {
        "grid": core.grid(day),
        "ledger": core.ledger(),
        "events": core.log.all(),
        "escalations": core.escalations.open(),
        "slots": core.slots.all(),
        "appointments": core.appointments.all(),
        "waitlist": core.waitlist.all(),
        "offers": core.offers.all(),
        "conversations": core.conversations.all(),
        "said": [core.transcript.all(c.id) for c in core.conversations.all()],
    }


def a_day_in_progress(world: World) -> None:
    """A patient moves a visit, which makes an offer to the waitlist, and asks a question."""
    conversation = world.start_verified(world.appointment_at(SlotType.FOLLOW_UP, 11, 20))
    world.core.transcript.append(conversation.id, Role.PATIENT, "Can I come earlier?")
    world.moves_to_the_first_alternative(conversation)
    world.core.outreach_tools.escalate(conversation.id, "CLINICAL_QUESTION", "A question.", "Call.")


def test_a_clinic_opened_again_is_where_it_stopped(path: Path):
    world = kept_in(path)
    a_day_in_progress(world)
    before = everything(world.core)
    world.core.close()

    again = opened_again(path, world)

    assert everything(again.core) == before
    assert before["escalations"] and before["offers"] and before["ledger"].slots_freed == 1


def test_a_stored_clinic_behaves_like_the_one_in_memory(path: Path):
    """The same steps give the same clinic, whether or not there is a file behind it."""
    stored, in_memory = kept_in(path), make_world()
    for world in (stored, in_memory):
        a_day_in_progress(world)

    assert stored.core.grid(CLINIC_DAY) == in_memory.core.grid(CLINIC_DAY)
    assert stored.core.ledger() == in_memory.core.ledger()
    assert [e.type for e in stored.core.log.all()] == [e.type for e in in_memory.core.log.all()]


def test_nothing_has_to_be_saved_for_a_stop_without_warning(path: Path):
    """The file is written after every event, so a clinic that just stops has lost
    nothing that an event followed."""
    world = kept_in(path)
    conversation = world.start_verified(world.appointment_at(SlotType.FOLLOW_UP, 11, 20))
    freed = world.moves_to_the_first_alternative(conversation)
    appointment = world.core.appointments.get(conversation.appointment_id)
    # No close and no save: the process is gone.

    again = opened_again(path, world).core

    assert again.appointments.get(appointment.id).slot_id == appointment.slot_id
    assert again.slots.get(appointment.slot_id).state is SlotState.BOOKED
    assert again.slots.get(freed).state is not SlotState.BOOKED
    assert again.conversations.get(conversation.id).identity is IdentityState.VERIFIED
    assert again.ledger() == world.core.ledger()


def test_a_change_no_event_follows_is_written_by_a_save(path: Path):
    world = kept_in(path)
    conversation = world.start_verified(world.appointment_at(SlotType.FOLLOW_UP, 11, 20))
    world.core.save()
    turns = conversation.patient_turns
    conversation.patient_turns += 1  # no event says so

    assert opened_again(path, world).core.conversations.get(conversation.id).patient_turns == turns
    world.core.save()
    kept = opened_again(path, world).core.conversations.get(conversation.id)
    assert kept.patient_turns == turns + 1


def test_a_hold_for_a_person_is_still_held_after_a_restart(path: Path):
    """Someone other than the patient may be writing. A restart must not lift that."""
    world = kept_in(path)
    conversation = world.start_verified(world.appointment_at(SlotType.FOLLOW_UP, 11, 20))
    tools = world.core.outreach_tools
    slot_id = tools.find_alternatives(conversation.id)["alternatives"][0]["slot_id"]
    tools.escalate(conversation.id, "THIRD_PARTY", "Her daughter is writing.", "Call the patient.")
    world.next_turn(conversation)
    world.core.close()

    again = opened_again(path, world)
    tools = again.core.outreach_tools

    assert tools.hold_slot(conversation.id, slot_id)["code"] == "WAITING_FOR_A_PERSON"
    (waiting,) = again.core.escalations.open()
    again.core.coordinator.resolve(waiting.id, "RESOLVED")
    assert tools.hold_slot(conversation.id, slot_id)["ok"]


def stopped_for_a_person(world: World):
    """A visit whose conversation was stopped and waits for a coordinator."""
    appointment = world.appointment_at(SlotType.FOLLOW_UP, 11, 20)
    conversation = world.start_verified(appointment)
    stopped = world.core.outreach_tools.escalate(
        conversation.id, "AGENT_UNCERTAIN", "Not sure what the patient wants.", "Call."
    )
    return appointment, conversation, stopped["escalation_id"]


def test_a_visit_with_a_person_still_knows_what_it_was_after_a_restart(path: Path):
    world = kept_in(path)
    appointment, conversation, escalation_id = stopped_for_a_person(world)
    world.core.close()

    again = opened_again(path, world).core

    kept = again.appointments.get(appointment.id)
    assert kept.status is AppointmentStatus.ESCALATED
    assert kept.status_before_handover is AppointmentStatus.IN_OUTREACH
    # So a hand-back after the restart puts it back where it was.
    again.coordinator.resolve(escalation_id, "RESOLVED", resume_conversation=True)
    assert kept.status is AppointmentStatus.IN_OUTREACH
    assert again.conversations.get(conversation.id).status is ConversationStatus.ACTIVE


def test_what_a_coordinator_resolved_is_still_resolved_after_a_restart(path: Path):
    world = kept_in(path)
    appointment, conversation, escalation_id = stopped_for_a_person(world)
    world.core.coordinator.resolve(escalation_id, "RESOLVED", note="called the patient")
    before = everything(world.core)
    # No close and no save: the resolve was an event, and the file is written after each.

    again = opened_again(path, world).core

    assert everything(again) == before
    assert again.appointments.get(appointment.id).status is AppointmentStatus.RESOLVED_BY_PERSON
    kept = again.conversations.get(conversation.id)
    assert kept.status is ConversationStatus.CLOSED and kept.outcome is Outcome.ESCALATED
    assert again.escalations.open() == []
    card = next(c for c in again.grid(CLINIC_DAY) if c.slot_id == appointment.slot_id)
    assert card.state is CardState.RESOLVED_BY_PERSON


def test_a_locked_identity_check_is_still_locked_after_a_restart(path: Path):
    world = kept_in(path)
    conversation = world.start(world.appointment_at(SlotType.FOLLOW_UP, 11, 20))
    world.core.outreach_tools.request_identity_check(conversation.id)
    for _ in range(world.core.config.max_identity_attempts):
        world.core.patient.submit_identity(conversation.id, WRONG_DOB)
    world.core.close()

    again = opened_again(path, world)

    kept = again.core.conversations.get(conversation.id)
    assert kept.identity is IdentityState.FAILED and kept.status is ConversationStatus.CLOSED
    with pytest.raises(ConversationNotActive):  # the right date no longer opens it
        again.core.patient.submit_identity(conversation.id, world.dob(kept.patient_id))
    assert not kept.details_disclosed


def test_a_hold_on_a_slot_still_runs_out_after_a_restart(path: Path):
    world = kept_in(path)
    conversation = world.start_verified(world.appointment_at(SlotType.FOLLOW_UP, 11, 20))
    tools = world.core.outreach_tools
    slot_id = tools.find_alternatives(conversation.id)["alternatives"][0]["slot_id"]
    world.next_turn(conversation)
    assert tools.hold_slot(conversation.id, slot_id)["ok"]
    world.core.close()

    again = opened_again(path, world)

    assert again.core.slots.get(slot_id).state is SlotState.HELD
    again.clock.advance(minutes=11)
    assert again.core.slots.get(slot_id).is_available(again.clock.now())


def test_the_scores_come_back_without_being_logged_twice(path: Path):
    world = kept_in(path)
    appointment = world.appointment_at(SlotType.FOLLOW_UP, 11, 20)
    score = world.core.risk.score_for(appointment.id)
    logged = len(world.core.log.all())
    world.core.close()

    again = opened_again(path, world).core

    assert again.risk.score_for(appointment.id).probability == score.probability
    assert again.risk.score_for(appointment.id).drivers == score.drivers
    assert len(again.log.all()) == logged


def test_a_clinic_that_let_go_of_its_file_goes_on_in_memory(path: Path):
    world = kept_in(path)
    conversation = world.start_verified(world.appointment_at(SlotType.FOLLOW_UP, 11, 20))
    world.core.close()

    world.moves_to_the_first_alternative(conversation)  # late work, after the close

    assert world.core.ledger().slots_freed == 1
    assert opened_again(path, world).core.ledger().slots_freed == 0


def test_the_video_rule_answers_the_same_after_a_restart(path: Path):
    def answers(core: Core) -> dict:
        return {a.id: core.scheduling.why_not_video(a.id) for a in core.appointments.all()}

    world = kept_in(path)
    before = answers(world.core)
    world.core.close()

    again = opened_again(path, world)

    assert answers(again.core) == before
    assert len(set(before.values())) == 3  # a type in person, too long after, and allowed


def test_a_test_still_goes_with_its_visit_after_a_restart(path: Path):
    before = kept_in(path)
    scheduling, agent = before.core.scheduling, Ctx(Actor.AGENT)
    moved = before.appointment_at(SlotType.NEW_CONSULT, 10)  # will move with its test
    released = before.appointment_at(SlotType.NEW_CONSULT, 13)  # the doctor needs no test
    given_up = before.slot_of(scheduling.paired_test_of(released.id))
    before.core.coordinator.release_test(given_up.id)
    kept_and_free = scheduling.test_slot_kept_for(
        before.open_slot(SlotType.NEW_CONSULT, CLINIC_DAY, 11, 20)
    )

    after = opened_again(path, before)
    core = after.core

    assert everything(core) == everything(before.core)
    # The released time is anyone's, and its visit still needs no test.
    assert not core.slots.get(given_up.id).kept_for_a_visit
    assert core.appointments.get(released.id).test_not_needed is True
    assert core.scheduling.paired_test_of(released.id) is None
    # A kept time is still nobody else's.
    with pytest.raises(RuleViolation):
        core.scheduling.hold(
            after.demo_appointment(SlotType.SPIROMETRY).id, kept_and_free.id, frozenset(), agent
        )
    assert core.backfill.offer_slot(kept_and_free.id) is None
    # And a visit that moves after the restart takes its test along.
    visit = core.appointments.get(moved.id)
    test = core.scheduling.paired_test_of(visit.id)
    assert test is not None and test.paired_with == visit.id
    new_consult = after.open_slot(SlotType.NEW_CONSULT, CLINIC_DAY, 11, 20)
    core.scheduling.hold(visit.id, new_consult.id, frozenset(), agent)
    core.scheduling.reschedule(visit.id, new_consult.id, frozenset(), agent)
    assert test.slot_id == kept_and_free.id
    assert core.slots.get(kept_and_free.id).state is SlotState.BOOKED
    assert len(events_of(core.log, EventType.PAIRED_TEST_MOVED)) == 1
