"""What may and may not happen to an appointment."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from hadir.scheduling.domain.appointment import AppointmentStatus, Modality
from hadir.scheduling.domain.slot_types import SlotType
from hadir.shared.errors import NotPermitted, RuleViolation, VideoNotAllowed
from hadir.shared.events import Actor
from tests.builders import CLINIC_DAY, POLICY, at, make_appointment, make_slot

RECENT = CLINIC_DAY - timedelta(days=3)  # an earlier visit well within the days allowed


def appointment_of(slot_type: SlotType, follows_visit_on: date | None = None):
    return make_appointment(
        make_slot(slot_type, at(CLINIC_DAY, 9)), follows_visit_on=follows_visit_on
    )


@pytest.mark.parametrize(
    "slot_type", [SlotType.SPIROMETRY, SlotType.NEW_CONSULT, SlotType.SCREENING_CONSULT]
)
def test_in_person_types_cannot_become_video(slot_type):
    appointment = appointment_of(slot_type, follows_visit_on=RECENT)

    with pytest.raises(VideoNotAllowed):
        appointment.convert_to_video(POLICY, CLINIC_DAY)

    assert appointment.modality is Modality.IN_PERSON


def test_a_follow_up_soon_after_the_visit_it_follows_can_become_video():
    appointment = appointment_of(SlotType.FOLLOW_UP, follows_visit_on=RECENT)
    appointment.convert_to_video(POLICY, CLINIC_DAY)

    assert appointment.modality is Modality.VIDEO
    assert appointment.status is AppointmentStatus.CONVERTED_TO_VIDEO


@pytest.mark.parametrize(
    "follows_visit_on",
    [None, CLINIC_DAY - timedelta(days=15), CLINIC_DAY + timedelta(days=1)],
    ids=["no earlier visit on record", "fifteen days after", "before the visit it follows"],
)
def test_a_follow_up_the_video_rule_refuses_stays_as_it_was(follows_visit_on):
    appointment = appointment_of(SlotType.FOLLOW_UP, follows_visit_on=follows_visit_on)

    with pytest.raises(VideoNotAllowed):
        appointment.convert_to_video(POLICY, CLINIC_DAY)

    assert appointment.modality is Modality.IN_PERSON
    assert appointment.status is AppointmentStatus.SCHEDULED


def test_the_day_that_counts_is_the_day_the_visit_is_booked_for():
    fourteen_days_before = CLINIC_DAY - timedelta(days=14)
    appointment = appointment_of(SlotType.FOLLOW_UP, follows_visit_on=fourteen_days_before)

    with pytest.raises(VideoNotAllowed):
        appointment.convert_to_video(POLICY, CLINIC_DAY + timedelta(days=1))
    appointment.convert_to_video(POLICY, CLINIC_DAY)

    assert appointment.modality is Modality.VIDEO


def test_a_video_visit_that_is_moved_is_in_person_unless_the_new_day_allows_video():
    stays, goes_back = (appointment_of(SlotType.FOLLOW_UP, RECENT) for _ in range(2))
    for appointment in (stays, goes_back):
        appointment.convert_to_video(POLICY, CLINIC_DAY)

    stays.move_to("slot-2", late_new_patient=False, may_stay_video=True)
    goes_back.move_to("slot-2", late_new_patient=False)

    assert stays.modality is Modality.VIDEO
    assert goes_back.modality is Modality.IN_PERSON


@pytest.mark.parametrize("actor", [Actor.AGENT, Actor.PATIENT, Actor.SYSTEM])
def test_only_a_coordinator_can_cancel_without_rebooking(actor):
    appointment = appointment_of(SlotType.FOLLOW_UP)

    with pytest.raises(NotPermitted):
        appointment.cancel(actor)

    assert appointment.status is not AppointmentStatus.CANCELLED


def test_a_coordinator_can_cancel():
    appointment = appointment_of(SlotType.FOLLOW_UP)
    appointment.cancel(Actor.COORDINATOR)
    assert appointment.status is AppointmentStatus.CANCELLED


def test_a_cancelled_appointment_cannot_be_changed():
    appointment = appointment_of(SlotType.FOLLOW_UP)
    appointment.cancel(Actor.COORDINATOR)

    with pytest.raises(RuleViolation):
        appointment.confirm()
    with pytest.raises(RuleViolation):
        appointment.move_to("another-slot", late_new_patient=False)


def test_a_cancelled_appointment_cannot_be_cancelled_again():
    """Its slot may be someone else's by now. A second cancel must not free it."""
    appointment = appointment_of(SlotType.FOLLOW_UP)
    appointment.cancel(Actor.COORDINATOR)

    with pytest.raises(RuleViolation):
        appointment.cancel(Actor.COORDINATOR)


# --- handed to a person, and back -------------------------------------------------

ESCALATED = AppointmentStatus.ESCALATED
IN_OUTREACH = AppointmentStatus.IN_OUTREACH
BY_PERSON = AppointmentStatus.RESOLVED_BY_PERSON


def in_outreach():
    appointment = appointment_of(SlotType.FOLLOW_UP, follows_visit_on=RECENT)
    appointment.start_outreach()
    return appointment


def confirmed(appointment) -> None:
    appointment.confirm()


def moved(appointment) -> None:
    appointment.move_to("another-slot", late_new_patient=False)


def by_video(appointment) -> None:
    appointment.convert_to_video(POLICY, CLINIC_DAY)


def test_an_appointment_remembers_what_it_was_before_it_was_handed_to_a_person():
    appointment = in_outreach()
    assert appointment.status_before_handover is None

    appointment.mark_escalated()

    assert appointment.status is ESCALATED
    assert appointment.status_before_handover is IN_OUTREACH


def test_a_second_hand_over_does_not_forget_what_came_before_the_first():
    appointment = in_outreach()
    appointment.confirm()
    appointment.mark_escalated()

    appointment.mark_escalated()  # a second matter, while the first is still with a person

    assert appointment.status is ESCALATED
    assert appointment.status_before_handover is AppointmentStatus.CONFIRMED


@pytest.mark.parametrize("to_the_agent", [True, False])
@pytest.mark.parametrize("reach_a_result", [confirmed, moved, by_video])
def test_a_visit_with_a_result_has_it_again_once_the_person_is_done(reach_a_result, to_the_agent):
    appointment = in_outreach()
    reach_a_result(appointment)
    result = appointment.status
    appointment.mark_escalated()

    appointment.back_from_a_person(to_the_agent=to_the_agent)

    assert appointment.status is result
    assert appointment.status_before_handover is None


def test_a_visit_given_back_to_the_agent_is_where_it_was():
    appointment = in_outreach()
    appointment.mark_escalated()

    appointment.back_from_a_person(to_the_agent=True)

    assert appointment.status is IN_OUTREACH
    assert appointment.status_before_handover is None


def test_a_visit_a_person_dealt_with_says_so():
    appointment = in_outreach()
    appointment.mark_escalated()

    appointment.back_from_a_person(to_the_agent=False)

    assert appointment.status is BY_PERSON
    assert appointment.status_before_handover is None


def test_a_visit_handed_over_before_anything_was_remembered_goes_back_into_outreach():
    """A clinic stored before appointments remembered this has nothing to go back to."""
    appointment = in_outreach()
    appointment.status = ESCALATED

    appointment.back_from_a_person(to_the_agent=True)

    assert appointment.status is IN_OUTREACH


@pytest.mark.parametrize("to_the_agent", [True, False])
def test_only_a_visit_that_is_with_a_person_comes_back_from_one(to_the_agent):
    appointment = in_outreach()
    appointment.confirm()

    appointment.back_from_a_person(to_the_agent=to_the_agent)

    assert appointment.status is AppointmentStatus.CONFIRMED


def test_a_visit_in_outreach_that_a_person_settled_says_so():
    appointment = in_outreach()

    appointment.settled_by_a_person()

    assert appointment.status is BY_PERSON


def test_a_visit_with_a_person_that_a_person_settled_says_so_or_keeps_its_result():
    waiting, was_confirmed = in_outreach(), in_outreach()
    was_confirmed.confirm()
    for appointment in (waiting, was_confirmed):
        appointment.mark_escalated()
        appointment.settled_by_a_person()

    assert waiting.status is BY_PERSON
    assert was_confirmed.status is AppointmentStatus.CONFIRMED
    assert waiting.status_before_handover is None


@pytest.mark.parametrize("reach_a_result", [confirmed, moved, by_video])
def test_a_person_settling_a_matter_does_not_undo_a_result(reach_a_result):
    appointment = in_outreach()
    reach_a_result(appointment)
    result = appointment.status

    appointment.settled_by_a_person()

    assert appointment.status is result


def test_a_cancelled_visit_stays_cancelled_whatever_a_person_resolves():
    escalated_first, plain = in_outreach(), in_outreach()
    escalated_first.mark_escalated()
    for appointment in (escalated_first, plain):
        appointment.cancel(Actor.COORDINATOR)

        appointment.back_from_a_person(to_the_agent=True)
        appointment.back_from_a_person(to_the_agent=False)
        appointment.settled_by_a_person()

        assert appointment.status is AppointmentStatus.CANCELLED


def test_a_visit_a_person_dealt_with_can_still_be_confirmed_or_cancelled():
    """The new status ends nothing: the visit is still booked."""
    appointment, other = in_outreach(), in_outreach()
    for each in (appointment, other):
        each.settled_by_a_person()

    appointment.confirm()
    other.cancel(Actor.COORDINATOR)

    assert appointment.status is AppointmentStatus.CONFIRMED
    assert other.status is AppointmentStatus.CANCELLED
