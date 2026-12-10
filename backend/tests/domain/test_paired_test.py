"""The breathing test that goes with a new patient's visit.

From the clinic's consultant: a new patient usually has a breathing test with
the consult, a test takes 30 minutes, and when the doctor says a visit needs no
test, the test's time is free for someone else. A consult takes 20 minutes.
"""

from __future__ import annotations

import pytest

from hadir.scheduling.domain import booking
from hadir.scheduling.domain.appointment import AppointmentStatus
from hadir.scheduling.domain.slot import SlotState
from hadir.scheduling.domain.slot_types import DEFAULT_SLOT_RULES, SlotType
from hadir.shared.errors import NotPermitted, RuleViolation
from hadir.shared.events import Actor
from tests.builders import (
    CLINIC_DAY,
    NOW,
    POLICY,
    TTL,
    at,
    booked,
    kept_after,
    make_appointment,
    make_slot,
)

NC, SP, FU = SlotType.NEW_CONSULT, SlotType.SPIROMETRY, SlotType.FOLLOW_UP


def a_visit(hour: int = 9, minute: int = 0, appointment_id: str = "visit"):
    """A new patient's consult, booked, and the test slot kept after it."""
    consult = booked(
        make_slot(NC, at(CLINIC_DAY, hour, minute), f"consult-{hour}{minute}"), appointment_id
    )
    return make_appointment(consult, appointment_id), consult, kept_after(consult)


def with_its_test(hour: int = 9):
    visit, consult, test_slot = a_visit(hour)
    test = booking.book_paired_test(visit, consult, test_slot, "test", NOW, TTL)
    return visit, consult, test, test_slot


# --- how long a test takes, and which slot is kept for it ---------------------------


def test_a_breathing_test_takes_thirty_minutes():
    assert DEFAULT_SLOT_RULES[SP].minutes == 30
    assert make_slot(SP, at(CLINIC_DAY, 9)).end == at(CLINIC_DAY, 9, 30)


def test_a_consult_with_a_doctor_takes_twenty_minutes():
    for kind in (NC, FU, SlotType.SCREENING_CONSULT):
        assert DEFAULT_SLOT_RULES[kind].minutes == 20
    assert make_slot(NC, at(CLINIC_DAY, 9)).end == at(CLINIC_DAY, 9, 20)


def test_the_slot_kept_for_a_visit_starts_when_the_consult_ends():
    _, consult, test_slot = a_visit(9)

    assert test_slot.start == consult.end == at(CLINIC_DAY, 9, 20)
    assert test_slot.kept_for_a_visit and test_slot.follows_slot_id == consult.id
    assert not consult.kept_for_a_visit


# --- who gets a test --------------------------------------------------------------------


def test_a_new_patients_consult_comes_with_a_test_and_no_other_visit_does():
    new_patient, _, _ = a_visit()
    returning = make_appointment(make_slot(NC, at(CLINIC_DAY, 10)), is_new_patient=False)
    follow_up = make_appointment(make_slot(FU, at(CLINIC_DAY, 11)), is_new_patient=True)

    assert booking.needs_a_test(new_patient)
    assert not booking.needs_a_test(returning)
    assert not booking.needs_a_test(follow_up)


def test_a_visit_the_doctor_says_needs_no_test_gets_none():
    visit, _, _ = a_visit()
    visit.test_not_needed = True

    assert not booking.needs_a_test(visit)


# --- booking the test -------------------------------------------------------------------


def test_the_test_is_booked_in_the_kept_slot_for_the_same_patient():
    visit, consult, test, test_slot = with_its_test()

    assert test.type is SP and test.patient_id == visit.patient_id
    assert test.paired_with == visit.id and test.slot_id == test_slot.id
    assert test_slot.state is SlotState.BOOKED and test_slot.appointment_id == test.id
    assert test_slot.kept_for_a_visit  # still the visit's, now with a test in it
    assert visit.test_to_arrange is False


def test_a_test_is_not_booked_in_a_slot_that_is_not_kept_for_the_visit():
    visit, consult, _ = a_visit(9)
    anyones = make_slot(SP, at(CLINIC_DAY, 10), "anyones")
    _, other_consult, others = a_visit(11, appointment_id="other")
    a_consult = make_slot(NC, consult.end, "not-a-test", follows=consult)

    for wrong in (anyones, others, a_consult):
        with pytest.raises(RuleViolation):
            booking.book_paired_test(visit, consult, wrong, "test", NOW, TTL)
        assert wrong.state is SlotState.OPEN and wrong.appointment_id is None


def test_a_visit_that_needs_no_test_cannot_be_given_one():
    consult = booked(make_slot(NC, at(CLINIC_DAY, 9), "consult"), "visit")
    returning = make_appointment(consult, "visit", is_new_patient=False)
    test_slot = kept_after(consult)

    with pytest.raises(RuleViolation):
        booking.book_paired_test(returning, consult, test_slot, "test", NOW, TTL)

    assert test_slot.state is SlotState.OPEN


def test_the_kept_slot_is_booked_only_once():
    visit, consult, _, test_slot = with_its_test()

    with pytest.raises(RuleViolation):
        booking.book_paired_test(visit, consult, test_slot, "second", NOW, TTL)


# --- the test follows its visit ------------------------------------------------------------


def moved_to(hour: int, visit, old_consult, minute: int = 0):
    """Move the visit to another consult slot, the way a reschedule does."""
    new_consult = make_slot(NC, at(CLINIC_DAY, hour, minute), f"consult-{hour}{minute}")
    new_consult.hold_for(visit.id, NOW, TTL)
    warned = POLICY.warnings_for(new_consult, visit.is_new_patient)
    booking.reschedule(visit, old_consult, new_consult, POLICY, warned, NOW)
    return new_consult


def test_the_test_moves_into_the_slot_kept_for_the_visits_new_time():
    visit, consult, test, old_test_slot = with_its_test(9)
    new_consult = moved_to(13, visit, consult)
    new_test_slot = kept_after(new_consult)

    booking.move_paired_test(test, old_test_slot, new_test_slot, visit, new_consult, NOW, TTL)

    assert test.slot_id == new_test_slot.id and new_test_slot.appointment_id == test.id
    assert new_test_slot.state is SlotState.BOOKED
    # The slot it left is free again, and still kept for whoever takes the old consult.
    assert old_test_slot.state is SlotState.FREED and old_test_slot.appointment_id is None
    assert old_test_slot.follows_slot_id == consult.id
    assert test.status is not AppointmentStatus.CANCELLED and visit.test_to_arrange is False


def test_a_test_does_not_move_into_a_slot_kept_for_another_visit():
    visit, consult, test, old_test_slot = with_its_test(9)
    new_consult = moved_to(13, visit, consult)
    _, _, others = a_visit(14, appointment_id="other")

    with pytest.raises(RuleViolation):
        booking.move_paired_test(test, old_test_slot, others, visit, new_consult, NOW, TTL)

    assert test.slot_id == old_test_slot.id and old_test_slot.state is SlotState.BOOKED
    assert others.state is SlotState.OPEN


def test_a_visit_moved_to_a_time_with_no_test_slot_is_left_for_a_person_to_arrange():
    visit, consult, test, test_slot = with_its_test(9)
    moved_to(15, visit, consult, minute=30)  # the last consult of the day: nothing is kept after it

    booking.leave_test_to_arrange(test, test_slot, visit)

    assert test.status is AppointmentStatus.CANCELLED
    assert test_slot.state is SlotState.FREED and test_slot.follows_slot_id == consult.id
    assert visit.test_to_arrange is True and visit.status is AppointmentStatus.RESCHEDULED


def test_a_cancelled_visit_takes_its_test_with_it_and_the_slot_stays_kept():
    visit, consult, test, test_slot = with_its_test(9)
    visit.cancel(Actor.COORDINATOR)

    booking.end_test_with_visit(test, test_slot, visit)

    assert test.status is AppointmentStatus.CANCELLED
    assert test_slot.state is SlotState.FREED and test_slot.kept_for_a_visit


def test_only_a_test_booked_with_a_visit_ends_with_it():
    visit, _, test, _ = with_its_test()

    with pytest.raises(NotPermitted):
        visit.end_with_its_visit()
    assert visit.status is not AppointmentStatus.CANCELLED

    test.end_with_its_visit()
    assert test.status is AppointmentStatus.CANCELLED
    with pytest.raises(RuleViolation):
        test.end_with_its_visit()  # it has ended already


def test_another_visits_test_is_never_touched():
    visit, _, _, _ = with_its_test(9)
    other_visit, other_consult, other_kept = a_visit(13, appointment_id="other")
    others_test = booking.book_paired_test(other_visit, other_consult, other_kept, "t2", NOW, TTL)

    for change in (
        lambda: booking.leave_test_to_arrange(others_test, other_kept, visit),
        lambda: booking.end_test_with_visit(others_test, other_kept, visit),
        lambda: booking.release_paired_test(others_test, other_kept, visit, Actor.COORDINATOR),
    ):
        with pytest.raises(RuleViolation):
            change()
    assert others_test.status is not AppointmentStatus.CANCELLED
    assert other_kept.state is SlotState.BOOKED and visit.test_not_needed is False


def test_no_conversation_is_started_about_a_test_that_is_booked_with_a_visit():
    """The patient is reached about the visit. The test has no chat of its own."""
    visit, _, test, _ = with_its_test()

    with pytest.raises(RuleViolation):
        test.start_outreach()
    assert test.status is AppointmentStatus.SCHEDULED

    visit.start_outreach()
    assert visit.status is AppointmentStatus.IN_OUTREACH


# --- the doctor says no test is needed ---------------------------------------------------------


def test_a_coordinator_releases_the_test_and_its_slot_is_anyones():
    visit, consult, test, test_slot = with_its_test()

    booking.release_paired_test(test, test_slot, visit, Actor.COORDINATOR)

    assert test.status is AppointmentStatus.CANCELLED
    assert test_slot.state is SlotState.FREED and test_slot.appointment_id is None
    assert not test_slot.kept_for_a_visit  # the waitlist may have it now
    assert visit.test_not_needed is True and not booking.needs_a_test(visit)
    assert visit.status is not AppointmentStatus.CANCELLED  # the visit itself stands


@pytest.mark.parametrize("actor", [Actor.AGENT, Actor.PATIENT, Actor.SYSTEM])
def test_nobody_but_a_coordinator_releases_a_test_and_a_refusal_changes_nothing(actor):
    visit, consult, test, test_slot = with_its_test()

    with pytest.raises(NotPermitted):
        booking.release_paired_test(test, test_slot, visit, actor)

    assert test.status is not AppointmentStatus.CANCELLED
    assert test_slot.state is SlotState.BOOKED and test_slot.kept_for_a_visit
    assert visit.test_not_needed is False


def test_a_test_is_released_once():
    visit, consult, test, test_slot = with_its_test()
    booking.release_paired_test(test, test_slot, visit, Actor.COORDINATOR)

    with pytest.raises(RuleViolation):
        booking.release_paired_test(test, test_slot, visit, Actor.COORDINATOR)


# --- a kept time with no test in it ----------------------------------------------------------


def a_returning_patients_visit():
    """A returning patient in a new-patient time. No test is booked, and the time after
    the visit is still kept."""
    consult = booked(make_slot(NC, at(CLINIC_DAY, 9), "consult"), "visit")
    return make_appointment(consult, "visit", is_new_patient=False), consult, kept_after(consult)


def test_a_coordinator_gives_away_a_kept_time_the_visit_before_it_does_not_use():
    visit, consult, kept = a_returning_patients_visit()

    booking.release_kept_slot(kept, consult, visit, Actor.COORDINATOR)

    assert not kept.kept_for_a_visit and kept.state is SlotState.OPEN  # anyone's now
    assert visit.test_not_needed is True
    assert visit.status is not AppointmentStatus.CANCELLED


@pytest.mark.parametrize("actor", [Actor.AGENT, Actor.PATIENT, Actor.SYSTEM])
def test_nobody_but_a_coordinator_gives_away_a_kept_time(actor):
    visit, consult, kept = a_returning_patients_visit()

    with pytest.raises(NotPermitted):
        booking.release_kept_slot(kept, consult, visit, actor)

    assert kept.kept_for_a_visit and visit.test_not_needed is False


def test_a_kept_time_is_given_away_only_for_the_visit_that_is_booked_before_it():
    visit, consult, kept = a_returning_patients_visit()
    elsewhere, other_consult, other_kept = a_visit(11, appointment_id="other")
    gone = make_appointment(consult, "gone", is_new_patient=False)
    gone.cancel(Actor.COORDINATOR)

    for wrong in (
        lambda: booking.release_kept_slot(other_kept, consult, visit, Actor.COORDINATOR),
        lambda: booking.release_kept_slot(kept, consult, elsewhere, Actor.COORDINATOR),
        lambda: booking.release_kept_slot(kept, consult, gone, Actor.COORDINATOR),
    ):
        with pytest.raises(RuleViolation):
            wrong()
    assert kept.kept_for_a_visit and other_kept.kept_for_a_visit
    assert visit.test_not_needed is False and elsewhere.test_not_needed is False


def test_a_kept_time_with_a_test_in_it_is_not_given_away_as_if_it_were_empty():
    visit, consult, test, test_slot = with_its_test()

    with pytest.raises(RuleViolation):
        booking.release_kept_slot(test_slot, consult, visit, Actor.COORDINATOR)

    assert test_slot.kept_for_a_visit and test_slot.state is SlotState.BOOKED
    assert test.status is not AppointmentStatus.CANCELLED and visit.test_not_needed is False


# --- what "leaves time for a test" means now -----------------------------------------------------


def test_a_consult_leaves_time_for_a_test_only_while_its_own_kept_slot_is_free():
    consult = make_slot(NC, at(CLINIC_DAY, 9), "consult")
    kept = kept_after(consult)
    anyones = make_slot(SP, at(CLINIC_DAY, 10), "anyones")
    others = kept_after(make_slot(NC, at(CLINIC_DAY, 11), "other-consult"))

    assert POLICY.has_same_day_test_after(consult, [kept, anyones, others])
    assert not POLICY.has_same_day_test_after(consult, [anyones, others])
    assert not POLICY.has_same_day_test_after(consult, [])
