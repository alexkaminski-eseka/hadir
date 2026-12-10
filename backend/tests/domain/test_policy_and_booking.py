"""The scheduling policy and the reschedule rules."""

from __future__ import annotations

import re
from datetime import date, time, timedelta

import pytest

from hadir.scheduling.domain import booking
from hadir.scheduling.domain.appointment import AppointmentStatus, Modality
from hadir.scheduling.domain.policy import NoVideo, PolicyWarning, SchedulingPolicy, Why
from hadir.scheduling.domain.slot import SlotState
from hadir.scheduling.domain.slot_types import DEFAULT_SLOT_RULES, SlotType
from hadir.shared.errors import (
    HoldExpired,
    RuleViolation,
    VideoNotAllowed,
    WarningNotAcknowledged,
)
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

NEXT_DAY = CLINIC_DAY + timedelta(days=1)
LATE = frozenset({PolicyWarning.LATE_NEW_PATIENT})


def new_consult(hour: int, minute: int = 0, day=NEXT_DAY, slot_id: str | None = None):
    return make_slot(SlotType.NEW_CONSULT, at(day, hour, minute), slot_id=slot_id)


# --- the late new-patient warning -------------------------------------------


def test_the_cutoff_leaves_room_for_a_consult_and_a_breathing_test():
    # A consult of 20 minutes and a test of 30, before the clinic closes at 16:00.
    assert POLICY.late_cutoff() == time(15, 10)


def test_a_new_patient_consult_after_the_cutoff_carries_a_warning():
    assert POLICY.warnings_for(new_consult(15, 10), is_new_patient=True) == frozenset()
    assert POLICY.warnings_for(new_consult(15, 20), is_new_patient=True) == LATE
    assert POLICY.warnings_for(new_consult(15, 40), is_new_patient=True) == LATE


def test_the_warning_only_applies_to_new_patients_in_new_consult_slots():
    late_follow_up = make_slot(SlotType.FOLLOW_UP, at(NEXT_DAY, 15, 40))

    assert POLICY.warnings_for(new_consult(15, 30), is_new_patient=False) == frozenset()
    assert POLICY.warnings_for(late_follow_up, is_new_patient=True) == frozenset()


def test_a_late_slot_cannot_be_booked_without_the_patients_acknowledgement():
    old = booked(new_consult(10, 0, day=CLINIC_DAY), "apt-1")
    late = new_consult(15, 30)
    appointment = make_appointment(old)
    late.hold_for(appointment.id, NOW, TTL)

    with pytest.raises(WarningNotAcknowledged):
        booking.reschedule(appointment, old, late, POLICY, acknowledged=set(), now=NOW)

    # The refusal changed nothing.
    assert appointment.slot_id == old.id
    assert old.state is SlotState.BOOKED
    assert late.state is SlotState.HELD


def test_a_late_slot_can_be_booked_once_the_patient_has_accepted_the_warning():
    old = booked(new_consult(10, 0, day=CLINIC_DAY), "apt-1")
    late = new_consult(15, 30)
    appointment = make_appointment(old)
    late.hold_for(appointment.id, NOW, TTL)

    booking.reschedule(appointment, old, late, POLICY, acknowledged=LATE, now=NOW)

    assert appointment.slot_id == late.id
    assert appointment.late_new_patient is True
    assert appointment.status is AppointmentStatus.RESCHEDULED
    assert old.state is SlotState.FREED
    assert late.state is SlotState.BOOKED


# --- ranking ----------------------------------------------------------------


def test_ranking_puts_paired_slots_first_and_warned_slots_last():
    early = new_consult(9, 0, slot_id="early")
    paired = new_consult(13, 30, slot_id="paired")
    late = new_consult(15, 30, slot_id="late")
    open_slots = [early, paired, late, kept_after(early), kept_after(paired)]

    # The test slot kept for each of the two earlier consults is free, so both are
    # paired and the earlier one comes first. Nothing is kept after the late one.
    ranked = POLICY.rank([late, paired, early], True, open_slots)
    assert [item.slot.id for item in ranked] == ["early", "paired", "late"]
    assert [item.why for item in ranked] == [Why.SAME_DAY_TEST, Why.SAME_DAY_TEST, Why.LATE_SLOT]
    assert ranked[-1].warnings == LATE


def test_a_slot_with_no_test_after_it_ranks_below_a_paired_one():
    other_day = NEXT_DAY + timedelta(days=1)
    unpaired_earlier_day = new_consult(9, 0, day=NEXT_DAY, slot_id="unpaired")
    paired_later_day = new_consult(13, 30, day=other_day, slot_id="paired")
    # The slot kept for the earlier consult is taken, so it is not among the open ones.
    # A test slot that anyone may take, later that day, does not make up for it.
    anyones = make_slot(SlotType.SPIROMETRY, at(NEXT_DAY, 10, 0), "anyones")
    open_slots = [unpaired_earlier_day, paired_later_day, kept_after(paired_later_day), anyones]

    ranked = POLICY.rank([unpaired_earlier_day, paired_later_day], True, open_slots)

    assert [item.slot.id for item in ranked] == ["paired", "unpaired"]
    assert [item.why for item in ranked] == [Why.SAME_DAY_TEST, Why.EARLIEST]


def test_existing_patients_are_ranked_by_time_only():
    first = make_slot(SlotType.FOLLOW_UP, at(NEXT_DAY, 9), slot_id="first")
    second = make_slot(SlotType.FOLLOW_UP, at(NEXT_DAY, 15, 40), slot_id="second")

    ranked = POLICY.rank([second, first], False, [first, second])

    assert [item.slot.id for item in ranked] == ["first", "second"]
    assert all(item.why is Why.EARLIEST and not item.warnings for item in ranked)


# --- reschedule -------------------------------------------------------------


def test_reschedule_must_keep_the_same_slot_type():
    old = booked(make_slot(SlotType.SPIROMETRY, at(CLINIC_DAY, 9)), "apt-1")
    follow_up = make_slot(SlotType.FOLLOW_UP, at(NEXT_DAY, 9))
    appointment = make_appointment(old)
    follow_up.hold_for(appointment.id, NOW, TTL)

    with pytest.raises(RuleViolation):
        booking.reschedule(appointment, old, follow_up, POLICY, set(), NOW)


def test_reschedule_needs_a_hold_owned_by_the_appointment():
    old = booked(make_slot(SlotType.SPIROMETRY, at(CLINIC_DAY, 9)), "apt-1")
    appointment = make_appointment(old)

    unheld = make_slot(SlotType.SPIROMETRY, at(NEXT_DAY, 8), slot_id="unheld")
    with pytest.raises(RuleViolation):
        booking.reschedule(appointment, old, unheld, POLICY, set(), NOW)

    held_by_other = make_slot(SlotType.SPIROMETRY, at(NEXT_DAY, 9), slot_id="other")
    held_by_other.hold_for("apt-2", NOW, TTL)
    with pytest.raises(RuleViolation):
        booking.reschedule(appointment, old, held_by_other, POLICY, set(), NOW)

    assert appointment.slot_id == old.id
    assert old.state is SlotState.BOOKED


def test_reschedule_fails_cleanly_when_the_hold_has_expired():
    old = booked(make_slot(SlotType.SPIROMETRY, at(CLINIC_DAY, 9)), "apt-1")
    new = make_slot(SlotType.SPIROMETRY, at(NEXT_DAY, 8))
    appointment = make_appointment(old)
    new.hold_for(appointment.id, NOW, TTL)

    with pytest.raises(HoldExpired):
        booking.reschedule(appointment, old, new, POLICY, set(), NOW + TTL)

    assert appointment.slot_id == old.id
    assert old.state is SlotState.BOOKED
    assert new.state is SlotState.OPEN


def test_reschedule_books_the_new_slot_and_frees_the_old_one():
    old = booked(make_slot(SlotType.SPIROMETRY, at(CLINIC_DAY, 9)), "apt-1")
    new = make_slot(SlotType.SPIROMETRY, at(NEXT_DAY, 8))
    appointment = make_appointment(old)
    new.hold_for(appointment.id, NOW, TTL)

    booking.reschedule(appointment, old, new, POLICY, set(), NOW)

    assert appointment.slot_id == new.id
    assert appointment.late_new_patient is False
    assert new.state is SlotState.BOOKED and new.appointment_id == appointment.id
    assert old.state is SlotState.FREED and old.appointment_id is None


# --- video visits ------------------------------------------------------------
# From the clinic's consultant: a video visit is only for a follow-up within 14 days of
# the visit it follows.


def days_before(days: int) -> date:
    return CLINIC_DAY - timedelta(days=days)


@pytest.mark.parametrize("days", [0, 1, 13, 14])
def test_a_follow_up_can_be_a_video_visit_up_to_fourteen_days_after_the_earlier_visit(days):
    assert POLICY.why_not_video(SlotType.FOLLOW_UP, days_before(days), CLINIC_DAY) is None


@pytest.mark.parametrize("days", [15, 16, 45, 400])
def test_a_follow_up_more_than_fourteen_days_after_the_earlier_visit_is_in_person(days):
    refused = POLICY.why_not_video(SlotType.FOLLOW_UP, days_before(days), CLINIC_DAY)

    assert refused is NoVideo.OUTSIDE_WINDOW


def test_a_follow_up_dated_before_the_visit_it_follows_is_in_person():
    the_day_after = CLINIC_DAY + timedelta(days=1)

    refused = POLICY.why_not_video(SlotType.FOLLOW_UP, the_day_after, CLINIC_DAY)

    assert refused is NoVideo.OUTSIDE_WINDOW


def test_a_follow_up_with_no_earlier_visit_on_record_is_in_person():
    assert POLICY.why_not_video(SlotType.FOLLOW_UP, None, CLINIC_DAY) is NoVideo.NO_EARLIER_VISIT


@pytest.mark.parametrize(
    "slot_type", [SlotType.SPIROMETRY, SlotType.NEW_CONSULT, SlotType.SCREENING_CONSULT]
)
def test_only_a_follow_up_can_be_a_video_visit_however_recent_the_earlier_visit(slot_type):
    assert POLICY.why_not_video(slot_type, days_before(3), CLINIC_DAY) is NoVideo.IN_PERSON_TYPE


def test_the_number_of_days_is_the_clinics_setting():
    one_week = SchedulingPolicy(
        clinic_close=time(16, 0), rules=DEFAULT_SLOT_RULES, video_follow_up_days=7
    )

    assert POLICY.video_follow_up_days == 14
    assert POLICY.why_not_video(SlotType.FOLLOW_UP, days_before(8), CLINIC_DAY) is None
    assert one_week.why_not_video(SlotType.FOLLOW_UP, days_before(7), CLINIC_DAY) is None
    assert (
        one_week.why_not_video(SlotType.FOLLOW_UP, days_before(8), CLINIC_DAY)
        is NoVideo.OUTSIDE_WINDOW
    )


@pytest.mark.parametrize(
    ("slot_type", "follows_visit_on", "says"),
    [
        (SlotType.SPIROMETRY, days_before(3), "has to be in person"),
        (SlotType.FOLLOW_UP, None, "no earlier visit on record"),
        (SlotType.FOLLOW_UP, days_before(15), "not within those days"),
    ],
)
def test_a_refusal_says_why_in_plain_words_and_names_no_date(slot_type, follows_visit_on, says):
    with pytest.raises(VideoNotAllowed) as refusal:
        POLICY.require_video(slot_type, follows_visit_on, CLINIC_DAY)

    message = str(refusal.value)
    assert refusal.value.code == "VIDEO_NOT_ALLOWED"
    assert says in message
    assert not re.search(r"\d{4}|\u2014|\u2013", message)  # no year, and no long dash


def a_video_follow_up(earlier_visit: date):
    old = booked(make_slot(SlotType.FOLLOW_UP, at(CLINIC_DAY, 9)), "apt-1")
    appointment = make_appointment(old, follows_visit_on=earlier_visit)
    appointment.convert_to_video(POLICY, CLINIC_DAY)
    return appointment, old


def moved_to(appointment, old, day: date):
    new = make_slot(SlotType.FOLLOW_UP, at(day, 10), slot_id="new")
    new.hold_for(appointment.id, NOW, TTL)
    booking.reschedule(appointment, old, new, POLICY, set(), NOW)
    return appointment


def test_a_video_visit_moved_within_the_days_allowed_stays_a_video_visit():
    appointment, old = a_video_follow_up(days_before(10))

    moved_to(appointment, old, CLINIC_DAY + timedelta(days=4))  # the fourteenth day

    assert appointment.modality is Modality.VIDEO
    assert appointment.status is AppointmentStatus.RESCHEDULED


def test_a_video_visit_moved_past_the_days_allowed_is_in_person_again():
    appointment, old = a_video_follow_up(days_before(10))

    moved_to(appointment, old, CLINIC_DAY + timedelta(days=5))  # the fifteenth day

    assert appointment.modality is Modality.IN_PERSON
    assert appointment.status is AppointmentStatus.RESCHEDULED


def test_moving_an_in_person_visit_never_makes_it_a_video_visit():
    old = booked(make_slot(SlotType.FOLLOW_UP, at(CLINIC_DAY, 9)), "apt-1")
    appointment = make_appointment(old, follows_visit_on=days_before(3))

    moved_to(appointment, old, NEXT_DAY)

    assert appointment.modality is Modality.IN_PERSON
