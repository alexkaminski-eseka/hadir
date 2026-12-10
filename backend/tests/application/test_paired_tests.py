"""The breathing test that goes with a new patient's visit, in the seeded clinic.

A second test room holds one 30-minute time straight after each new-patient
consult, which takes 20 minutes. A test booked there follows its visit: it moves
with it, ends with it, and is given up only when a coordinator passes on the
doctor's word that no test is needed. A time that is kept for a visit is nobody
else's.
"""

from __future__ import annotations

import pytest

from hadir import seeding
from hadir.oversight.projections.grid import CardState
from hadir.scheduling.domain import booking
from hadir.scheduling.domain.appointment import AppointmentStatus, BookingOrigin
from hadir.scheduling.domain.policy import PolicyWarning
from hadir.scheduling.domain.slot import SlotState
from hadir.scheduling.domain.slot_types import SlotType
from hadir.shared.errors import NotPermitted, RuleViolation
from hadir.shared.events import Actor, Ctx, EventType, events_of
from tests.builders import CLINIC_DAY
from tests.world import NEXT_DAY, World

NC, SP, FU = SlotType.NEW_CONSULT, SlotType.SPIROMETRY, SlotType.FOLLOW_UP
LATE = frozenset({PolicyWarning.LATE_NEW_PATIENT})
COORDINATOR = Ctx(Actor.COORDINATOR)
CANCELLED = AppointmentStatus.CANCELLED


def visit_and_test(world: World, hour: int, minute: int = 0):
    """A seeded new patient's consult on the clinic day, with the test booked after it."""
    visit = world.appointment_at(NC, hour, minute)
    test = world.core.scheduling.paired_test_of(visit.id)
    assert test is not None
    return visit, world.slot_of(visit), test, world.slot_of(test)


def kept_after(world: World, consult):
    return world.core.scheduling.test_slot_kept_for(consult)


def card_for(world: World, slot_id: str):
    slot = world.core.slots.get(slot_id)
    return next(card for card in world.core.grid(slot.start.date()) if card.slot_id == slot_id)


def offers_of(world: World, slot_id: str) -> list:
    return [offer for offer in world.core.offers.all() if offer.slot_id == slot_id]


def freed(world: World, slot_id: str) -> list:
    events = events_of(world.core.log, EventType.SLOT_FREED)
    return [event for event in events if event.payload["slot_id"] == slot_id]


def move(world: World, visit, new_slot, acknowledged=frozenset()) -> None:
    """Move a visit into a free time, the way the tools do it, without a chat."""
    ctx = Ctx(Actor.AGENT)
    world.core.scheduling.hold(visit.id, new_slot.id, acknowledged, ctx)
    world.core.scheduling.reschedule(visit.id, new_slot.id, acknowledged, ctx)


def taken_from_the_waitlist(world: World, slot_id: str, *, new_patient: bool):
    """Pass the time down the waitlist until a patient of that kind takes it."""
    core, tools = world.core, world.core.backfill_tools
    while True:
        chat = world.backfill_conversation_for(slot_id)
        entry = core.waitlist.get(core.offers.get(chat.offer_id).waitlist_entry_id)
        if entry.is_new_patient is new_patient:
            break
        world.patient_writes(chat)
        assert tools.decline_offer(chat.id, "not that day")["status"] == "DECLINED"
    world.verify(chat)
    assert tools.get_offer(chat.id)["ok"]
    world.next_turn(chat)  # the offer goes out and the patient says yes
    accepted = tools.accept_offer(chat.id)
    assert accepted["status"] == "BOOKED"
    return core.appointments.get(core.slots.get(slot_id).appointment_id), accepted


# --- the seeded clinic ----------------------------------------------------------------


def test_every_new_patients_consult_has_its_test_straight_after_in_the_second_room(world: World):
    core = world.core
    visits = [a for a in core.appointments.all() if booking.needs_a_test(a)]
    tests = [a for a in core.appointments.all() if a.paired_with is not None]

    assert len(visits) == len(tests) == 8
    for visit in visits:
        consult = world.slot_of(visit)
        test = core.scheduling.paired_test_of(visit.id)
        test_slot = world.slot_of(test)
        assert test.type is SP and test.patient_id == visit.patient_id
        assert test_slot.resource == seeding.TEST_ROOM and test_slot.minutes == 30
        assert test_slot.start == consult.end and test_slot.follows_slot_id == consult.id
        assert test_slot.state is SlotState.BOOKED and test_slot.appointment_id == test.id


def test_a_time_is_kept_after_each_consult_that_leaves_room_and_none_after_the_last(world: World):
    core = world.core
    consults = [slot for slot in core.slots.all() if slot.type is NC]
    kept = [slot for slot in core.slots.all() if slot.kept_for_a_visit]

    assert {slot.resource for slot in kept} == {seeding.TEST_ROOM}
    assert all(slot.type is SP and slot.minutes == 30 for slot in kept)
    for consult in consults:
        after = [slot for slot in kept if slot.follows_slot_id == consult.id]
        if consult.start.time() > core.policy.late_cutoff():
            assert after == []  # the last two consults of the day: they carry the warning
        else:
            (test_slot,) = after
            assert test_slot.start == consult.end
    # Nothing else is in that room, and no test runs past the clinic's day.
    room = [slot for slot in core.slots.all() if slot.resource == seeding.TEST_ROOM]
    assert len(room) == len(kept)
    assert all(slot.end.time() <= core.config.clinic_close for slot in kept)


def test_a_test_booked_with_a_visit_is_never_contacted_on_its_own(world: World):
    core = world.core

    plan = core.prepare_run(CLINIC_DAY, "run-test")

    named = [contact.appointment_id for contact in plan.at_risk] + list(plan.reserved_for_demo)
    assert named and all(core.appointments.get(found).paired_with is None for found in named)
    flagged = events_of(core.log, EventType.APPOINTMENT_FLAGGED_AT_RISK)
    assert all(
        core.appointments.get(event.payload["appointment_id"]).paired_with is None
        for event in flagged
    )


def test_no_conversation_can_be_started_about_a_test_booked_with_a_visit(world: World):
    core = world.core
    _, _, test, _ = visit_and_test(world, 10)

    with pytest.raises(RuleViolation):
        core.engagement.start_outreach(test.id, run_id="run-test")

    assert core.conversations.all() == [] and test.status is AppointmentStatus.SCHEDULED
    assert events_of(core.log, EventType.OUTREACH_STARTED) == []


# --- what the patient and the agent are told ------------------------------------------


def test_the_patient_and_the_agent_are_told_when_the_test_is(world: World):
    core, tools = world.core, world.core.outreach_tools
    visit = world.demo_appointment(NC)
    conversation = world.start_verified(visit)

    told = tools.get_context(conversation.id)["appointment"]
    assert told["start_label"] == "Wednesday 9 December at 10:40"
    assert told["paired_test_start_label"] == "Wednesday 9 December at 11:00"
    assert told["test_to_arrange"] is False
    # The consult itself needs no preparation. The test booked with it does.
    assert told["prep_required"] is True
    prep = tools.get_prep_instructions(conversation.id)
    assert prep["required"] and prep["text"]
    assert tools.confirm_appointment(conversation.id)["prep_required"] is True

    shown = core.engagement.visit_for_patient(conversation.id)
    assert shown["start"] == "2026-12-09T10:40:00+04:00"
    assert shown["test_start"] == "2026-12-09T11:00:00+04:00"


def test_a_visit_without_a_test_says_nothing_about_one(world: World):
    core, tools = world.core, world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(FU))

    told = tools.get_context(conversation.id)["appointment"]

    assert told["paired_test_start_label"] is None and told["test_to_arrange"] is False
    assert told["prep_required"] is False
    assert "test_start" not in core.engagement.visit_for_patient(conversation.id)


# --- the test follows its visit -------------------------------------------------------


def test_a_moved_visit_takes_its_breathing_test_along(world: World):
    core, tools = world.core, world.core.outreach_tools
    visit = world.demo_appointment(NC)
    old_consult, test = world.slot_of(visit), core.scheduling.paired_test_of(visit.id)
    old_test_slot = world.slot_of(test)
    new_consult = world.open_slot(NC, NEXT_DAY, 13, 40)
    new_test_slot = kept_after(world, new_consult)
    conversation = world.start_verified(visit)

    tools.find_alternatives(conversation.id, requested_start=new_consult.start.isoformat())
    world.next_turn(conversation)  # the list goes out and the patient picks 13:40
    assert tools.hold_slot(conversation.id, new_consult.id)["ok"]
    moved = tools.reschedule(conversation.id, new_consult.id)

    assert moved["ok"] and moved["new_start_label"] == "Thursday 10 December at 13:40"
    assert moved["paired_test_start_label"] == "Thursday 10 December at 14:00"
    assert moved["test_to_arrange"] is False and moved["prep_required"] is True
    # One test, the same one, now in the time kept for the visit's new time.
    assert core.scheduling.paired_test_of(visit.id) is test
    assert test.slot_id == new_test_slot.id and test.status is not CANCELLED
    assert new_test_slot.state is SlotState.BOOKED and new_test_slot.appointment_id == test.id
    (event,) = events_of(core.log, EventType.PAIRED_TEST_MOVED)
    assert event.payload == {
        "appointment_id": test.id,
        "paired_with": visit.id,
        "from_slot": old_test_slot.id,
        "to_slot": new_test_slot.id,
    }
    assert event.conversation_id == conversation.id
    assert core.engagement.visit_for_patient(conversation.id)["test_start"] == (
        "2026-12-10T14:00:00+04:00"
    )

    # The consult's old time went to the waitlist. The test's old time did not: it is
    # still kept for whoever takes that consult.
    assert len(offers_of(world, old_consult.id)) == 1 and len(freed(world, old_consult.id)) == 1
    assert old_test_slot.state is SlotState.FREED and old_test_slot.appointment_id is None
    assert old_test_slot.follows_slot_id == old_consult.id
    assert offers_of(world, old_test_slot.id) == [] and freed(world, old_test_slot.id) == []
    assert core.ledger("run-test").slots_freed == 1  # one move frees one time, not two


def test_a_new_patient_who_takes_the_old_time_gets_the_test_kept_for_it(world: World):
    core = world.core
    visit, old_consult, _, old_test_slot = visit_and_test(world, 10)
    move(world, visit, world.open_slot(NC, NEXT_DAY, 13, 40))

    newcomer, accepted = taken_from_the_waitlist(world, old_consult.id, new_patient=True)

    assert accepted["paired_test_start_label"] == "Wednesday 9 December at 10:20"
    assert accepted["test_to_arrange"] is False and accepted["prep_required"] is True
    their_test = core.scheduling.paired_test_of(newcomer.id)
    assert their_test is not None and their_test.patient_id == newcomer.patient_id
    assert their_test.slot_id == old_test_slot.id and their_test.origin is BookingOrigin.BACKFILL
    assert old_test_slot.state is SlotState.BOOKED
    (event,) = events_of(core.log, EventType.PAIRED_TEST_BOOKED)
    assert event.payload == {
        "appointment_id": their_test.id,
        "paired_with": newcomer.id,
        "slot_id": old_test_slot.id,
    }
    # One time was refilled, not two: the test is part of the visit.
    assert core.ledger().slots_refilled == 1


def test_a_visit_moved_to_the_last_consult_of_the_day_is_left_for_a_person(world: World):
    core = world.core
    visit, old_consult, test, old_test_slot = visit_and_test(world, 10)
    late_consult = world.open_slot(NC, NEXT_DAY, 15, 40)
    assert kept_after(world, late_consult) is None

    move(world, visit, late_consult, LATE)

    assert test.status is CANCELLED and core.scheduling.paired_test_of(visit.id) is None
    assert visit.test_to_arrange is True and visit.late_new_patient is True
    assert visit.status is AppointmentStatus.RESCHEDULED
    (event,) = events_of(core.log, EventType.PAIRED_TEST_RELEASED)
    assert event.payload == {
        "appointment_id": test.id,
        "paired_with": visit.id,
        "slot_id": old_test_slot.id,
        "reason": "NO_TEST_SLOT_AFTER_VISIT",
    }
    assert {"late new patient", "test to arrange"} <= set(card_for(world, late_consult.id).badges)
    # The time the test left is not offered to anyone. It waits for the old consult.
    assert (
        old_test_slot.state is SlotState.FREED and old_test_slot.follows_slot_id == old_consult.id
    )
    assert offers_of(world, old_test_slot.id) == [] and freed(world, old_test_slot.id) == []


def test_a_visit_that_waits_for_a_test_gets_one_when_it_moves_to_a_time_with_room(world: World):
    core = world.core
    visit, _, first_test, _ = visit_and_test(world, 10)
    move(world, visit, world.open_slot(NC, NEXT_DAY, 15, 40), LATE)
    assert visit.test_to_arrange is True
    earlier = world.open_slot(NC, NEXT_DAY, 13, 40)

    move(world, visit, earlier)

    second_test = core.scheduling.paired_test_of(visit.id)
    assert second_test is not None and second_test is not first_test
    assert second_test.slot_id == kept_after(world, earlier).id
    assert visit.test_to_arrange is False and visit.late_new_patient is False
    assert "test to arrange" not in card_for(world, earlier.id).badges
    (event,) = events_of(core.log, EventType.PAIRED_TEST_BOOKED)
    assert event.payload["paired_with"] == visit.id


def test_a_cancelled_visit_takes_its_test_with_it(world: World):
    core, tools = world.core, world.core.outreach_tools
    visit = world.demo_appointment(NC)
    consult, test = world.slot_of(visit), core.scheduling.paired_test_of(visit.id)
    test_slot = world.slot_of(test)
    conversation = world.start_verified(visit)
    request = tools.escalate(conversation.id, "IRREVERSIBLE_ACTION", "asks to cancel", "call")

    core.coordinator.approve_cancellation(request["escalation_id"], note="confirmed by phone")

    assert visit.status is CANCELLED and test.status is CANCELLED
    (event,) = events_of(core.log, EventType.PAIRED_TEST_RELEASED)
    assert event.payload["reason"] == "VISIT_CANCELLED" and event.actor is Actor.COORDINATOR
    assert event.payload["appointment_id"] == test.id
    # The consult's time goes to the waitlist. The test's time stays kept for it.
    assert len(offers_of(world, consult.id)) == 1
    assert test_slot.state is SlotState.FREED and test_slot.follows_slot_id == consult.id
    assert offers_of(world, test_slot.id) == [] and freed(world, test_slot.id) == []
    assert len(events_of(core.log, EventType.APPOINTMENT_CANCELLED)) == 1  # the visit, once


# --- the doctor says no test is needed ------------------------------------------------


@pytest.mark.parametrize("named", ["the visit's slot", "the test's slot"])
def test_when_the_doctor_needs_no_test_its_time_goes_to_the_waitlist(world: World, named):
    core = world.core
    visit, consult, test, test_slot = visit_and_test(world, 10)

    answer = core.coordinator.release_test(consult.id if "visit" in named else test_slot.id)

    assert answer == {"slot_id": test_slot.id, "status": "RELEASED"}
    assert test.status is CANCELLED and core.scheduling.paired_test_of(visit.id) is None
    assert visit.test_not_needed is True and visit.test_to_arrange is False
    assert visit.status is AppointmentStatus.SCHEDULED and consult.appointment_id == visit.id
    (released,) = events_of(core.log, EventType.PAIRED_TEST_RELEASED)
    assert released.actor is Actor.COORDINATOR
    assert released.payload == {
        "appointment_id": test.id,
        "paired_with": visit.id,
        "slot_id": test_slot.id,
        "reason": "NOT_NEEDED",
    }
    # A freed breathing-test time, like any other: the waitlist is offered it at once.
    assert not test_slot.kept_for_a_visit
    (event,) = freed(world, test_slot.id)
    assert event.payload["type"] == "SPIROMETRY" and event.payload["value"] == 800
    (offer,) = offers_of(world, test_slot.id)
    assert core.waitlist.get(offer.waitlist_entry_id).eligible_types == frozenset({SP})
    assert card_for(world, test_slot.id).state is CardState.OFFER_PENDING
    assert "no test needed" in card_for(world, consult.id).badges
    assert card_for(world, consult.id).paired_slot_id is None

    taker, accepted = taken_from_the_waitlist(world, test_slot.id, new_patient=False)
    assert taker.type is SP and taker.paired_with is None  # an ordinary test, not tied to a visit
    assert accepted["paired_test_start_label"] is None
    assert card_for(world, test_slot.id).state is CardState.REFILLED
    assert (core.ledger().slots_freed, core.ledger().slots_refilled) == (1, 1)


@pytest.mark.parametrize("actor", [Actor.AGENT, Actor.PATIENT, Actor.SYSTEM])
def test_only_a_coordinator_can_say_that_no_test_is_needed(world: World, actor):
    core = world.core
    visit, consult, test, test_slot = visit_and_test(world, 10)

    for slot in (consult, test_slot):
        with pytest.raises(NotPermitted):
            core.scheduling.release_paired_test(slot.id, Ctx(actor))

    assert test.status is not CANCELLED and visit.test_not_needed is False
    assert test_slot.state is SlotState.BOOKED and test_slot.kept_for_a_visit
    assert events_of(core.log, EventType.PAIRED_TEST_RELEASED) == []
    assert freed(world, test_slot.id) == [] and offers_of(world, test_slot.id) == []
    # And the agent has no tool that could ask for it.
    for tools in (core.outreach_tools, core.backfill_tools):
        assert not [name for name in dir(tools) if "release" in name]


def test_a_release_is_refused_where_there_is_nothing_to_give_up(world: World):
    core = world.core
    open_consult = world.open_slot(NC, CLINIC_DAY, 11, 20)  # nobody has this visit yet
    late_visit_slot = world.open_slot(NC, CLINIC_DAY, 15, 40)  # nothing is kept after it
    ordinary_test = world.slot_of(world.demo_appointment(SP))  # not tied to any visit
    follow_up = world.slot_of(world.demo_appointment(FU))
    before = [(slot.id, slot.state, slot.follows_slot_id) for slot in core.slots.all()]

    for slot in (
        open_consult,
        kept_after(world, open_consult),
        late_visit_slot,
        ordinary_test,
        follow_up,
    ):
        with pytest.raises(RuleViolation):
            core.coordinator.release_test(slot.id)

    assert [(slot.id, slot.state, slot.follows_slot_id) for slot in core.slots.all()] == before
    assert events_of(core.log, EventType.PAIRED_TEST_RELEASED) == []
    assert events_of(core.log, EventType.SLOT_FREED) == []


def test_a_test_is_given_up_once(world: World):
    core = world.core
    _, consult, _, test_slot = visit_and_test(world, 10)
    core.coordinator.release_test(consult.id)

    for slot in (consult, test_slot):
        with pytest.raises(RuleViolation):
            core.coordinator.release_test(slot.id)

    assert len(events_of(core.log, EventType.PAIRED_TEST_RELEASED)) == 1
    assert len(freed(world, test_slot.id)) == 1


def test_a_visit_that_needs_no_test_moves_without_one(world: World):
    core = world.core
    visit, consult, _, _ = visit_and_test(world, 10)
    core.coordinator.release_test(consult.id)
    new_consult = world.open_slot(NC, NEXT_DAY, 13, 40)

    move(world, visit, new_consult)

    assert core.scheduling.paired_test_of(visit.id) is None
    assert visit.test_to_arrange is False and visit.test_not_needed is True
    assert kept_after(world, new_consult).state is SlotState.OPEN  # left for the next patient
    assert events_of(core.log, EventType.PAIRED_TEST_BOOKED) == []
    assert events_of(core.log, EventType.PAIRED_TEST_MOVED) == []


# --- a returning patient in a new-patient time ----------------------------------------


def a_returning_patient_takes_the_time(world: World):
    """A new patient moves away, and the returning patient on the waitlist takes the
    consult. No test is booked for them, so the time after it stays kept and empty."""
    visit, consult, _, test_slot = visit_and_test(world, 10)
    move(world, visit, world.open_slot(NC, NEXT_DAY, 13, 40))
    returning, accepted = taken_from_the_waitlist(world, consult.id, new_patient=False)
    return returning, accepted, consult, test_slot


def test_a_returning_patient_gets_no_test_and_the_time_after_the_visit_stays_kept(world: World):
    core = world.core

    returning, accepted, consult, test_slot = a_returning_patient_takes_the_time(world)

    assert accepted["paired_test_start_label"] is None and accepted["test_to_arrange"] is False
    assert accepted["prep_required"] is False
    assert core.scheduling.paired_test_of(returning.id) is None
    assert test_slot.kept_for_a_visit and test_slot.state is SlotState.FREED
    assert offers_of(world, test_slot.id) == []
    assert events_of(core.log, EventType.PAIRED_TEST_BOOKED) == []


def test_a_coordinator_can_give_that_empty_time_to_the_waitlist(world: World):
    core = world.core
    returning, _, consult, test_slot = a_returning_patient_takes_the_time(world)

    answer = core.coordinator.release_test(test_slot.id)

    assert answer == {"slot_id": test_slot.id, "status": "RELEASED"}
    assert not test_slot.kept_for_a_visit and returning.test_not_needed is True
    (released,) = events_of(core.log, EventType.PAIRED_TEST_RELEASED)
    assert released.payload == {
        "appointment_id": None,  # no test was booked in it
        "paired_with": returning.id,
        "slot_id": test_slot.id,
        "reason": "NOT_NEEDED",
    }
    assert len(freed(world, test_slot.id)) == 1 and len(offers_of(world, test_slot.id)) == 1
    assert card_for(world, test_slot.id).state is CardState.OFFER_PENDING
    with pytest.raises(RuleViolation):
        core.coordinator.release_test(consult.id)  # nothing is kept for this visit any more


# --- a kept time is nobody else's -----------------------------------------------------


def test_a_kept_time_is_never_listed_for_another_patients_test(world: World):
    core, tools = world.core, world.core.outreach_tools
    kept = kept_after(world, world.open_slot(NC, CLINIC_DAY, 11, 20))  # free, 11:40, room 2
    conversation = world.start_verified(world.demo_appointment(SP))

    listed = []
    for wish in ({}, {"requested_start": kept.start.isoformat()}, {"time_of_day": "morning"}):
        listed += tools.find_alternatives(conversation.id, **wish)["alternatives"]

    assert listed
    assert not [item for item in listed if core.slots.get(item["slot_id"]).kept_for_a_visit]


def test_a_kept_time_cannot_be_held_or_booked_for_another_appointment(world: World):
    core, tools = world.core, world.core.outreach_tools
    kept = kept_after(world, world.open_slot(NC, CLINIC_DAY, 11, 20))
    appointment = world.demo_appointment(SP)
    conversation = world.start_verified(appointment)

    with pytest.raises(RuleViolation):
        core.scheduling.hold(appointment.id, kept.id, frozenset(), Ctx(Actor.AGENT))
    assert tools.hold_slot(conversation.id, kept.id)["ok"] is False
    assert tools.reschedule(conversation.id, kept.id)["ok"] is False

    assert kept.state is SlotState.OPEN and kept.hold is None and kept.appointment_id is None
    assert appointment.slot_id != kept.id


def test_a_kept_time_is_not_offered_to_the_waitlist(world: World):
    core = world.core
    kept = kept_after(world, world.open_slot(NC, CLINIC_DAY, 11, 20))

    assert core.backfill.offer_slot(kept.id) is None

    assert offers_of(world, kept.id) == [] and kept.state is SlotState.OPEN


# --- the day sheet --------------------------------------------------------------------


def test_the_day_sheet_shows_a_test_with_its_visit(world: World):
    core = world.core
    visit, consult, _, test_slot = visit_and_test(world, 10)

    visit_card, test_card = card_for(world, consult.id), card_for(world, test_slot.id)

    assert visit_card.paired_slot_id == test_slot.id and test_card.paired_slot_id == consult.id
    assert "with visit" in test_card.badges and "with visit" not in visit_card.badges
    assert test_card.patient_name == visit_card.patient_name is not None
    assert test_card.resource == seeding.TEST_ROOM and test_card.type == "SPIROMETRY"
    assert visit_card.can_release_test and test_card.can_release_test

    # The test has no state of its own: it shows whatever its visit shows.
    core.prepare_run(CLINIC_DAY, "run-test")
    for seeded in [a for a in core.appointments.all() if a.paired_with is not None]:
        of_visit = card_for(world, core.appointments.get(seeded.paired_with).slot_id)
        assert card_for(world, seeded.slot_id).state is of_visit.state
    states = {card.state for card in core.grid(CLINIC_DAY) if "with visit" in card.badges}
    assert CardState.AT_RISK in states and CardState.SCHEDULED in states


def test_the_day_sheet_marks_a_time_that_is_kept_and_free(world: World):
    open_consult = world.open_slot(NC, CLINIC_DAY, 11, 20)
    kept = kept_after(world, open_consult)

    card = card_for(world, kept.id)

    assert card.state is CardState.OPEN and card.badges == ("kept for visit",)
    assert card.patient_name is None and card.paired_slot_id is None
    # Nobody has the visit before it, so there is nothing for a coordinator to give up.
    assert not card.can_release_test and not card_for(world, open_consult.id).can_release_test


def test_the_day_sheet_says_where_a_coordinator_can_give_up_a_test(world: World):
    core = world.core
    returning, _, consult, test_slot = a_returning_patient_takes_the_time(world)

    # An empty kept time after a returning patient's visit: both cards offer it.
    assert card_for(world, consult.id).can_release_test
    assert card_for(world, test_slot.id).can_release_test
    assert card_for(world, test_slot.id).badges == ("kept for visit",)

    core.coordinator.release_test(test_slot.id)

    assert not card_for(world, consult.id).can_release_test
    assert not card_for(world, test_slot.id).can_release_test
    # Nor on a visit that never had anything to do with a test.
    assert not card_for(world, world.demo_appointment(FU).slot_id).can_release_test
    assert not card_for(world, world.demo_appointment(SP).slot_id).can_release_test
