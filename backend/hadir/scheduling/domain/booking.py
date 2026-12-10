"""Booking rules that span more than one aggregate.

Every way of putting a patient into a slot goes through one of these functions,
so the scheduling policy cannot be skipped by any path.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from datetime import datetime, timedelta

from hadir.scheduling.domain.appointment import Appointment, AppointmentStatus, BookingOrigin
from hadir.scheduling.domain.policy import PolicyWarning, SchedulingPolicy
from hadir.scheduling.domain.slot import Slot, SlotState
from hadir.scheduling.domain.slot_types import SlotType
from hadir.scheduling.domain.waitlist import Offer, WaitlistEntry
from hadir.shared.errors import NotPermitted, RuleViolation
from hadir.shared.events import Actor


def reschedule(
    appointment: Appointment,
    old_slot: Slot,
    new_slot: Slot,
    policy: SchedulingPolicy,
    acknowledged: Collection[PolicyWarning],
    now: datetime,
) -> None:
    """Move an appointment into a slot it already holds, and free the old one.

    Checks run before anything changes, so a refusal leaves everything as it was.
    """
    if old_slot.id != appointment.slot_id:
        raise RuleViolation("that is not the appointment's current slot")
    if new_slot.id == old_slot.id:
        raise RuleViolation("the appointment is already in that slot")
    if new_slot.type is not appointment.type:
        raise RuleViolation("a reschedule must keep the same appointment type")
    warnings = policy.warnings_for(new_slot, appointment.is_new_patient)
    policy.require_acknowledged(new_slot, appointment.is_new_patient, acknowledged)
    # A video visit that leaves the days in which video is allowed is in person again.
    not_video = policy.why_not_video(
        appointment.type, appointment.follows_visit_on, new_slot.start.date()
    )

    new_slot.book(holder_id=appointment.id, appointment_id=appointment.id, now=now)
    old_slot.free()
    appointment.move_to(
        new_slot.id, late_new_patient=bool(warnings), may_stay_video=not_video is None
    )


def needs_a_test(appointment: Appointment) -> bool:
    """A new patient's consult usually comes with a breathing test straight after it.

    Not once the doctor has said that this visit needs none.
    """
    return (
        appointment.type is SlotType.NEW_CONSULT
        and appointment.is_new_patient
        and not appointment.test_not_needed
    )


def _require_kept_for(visit_slot: Slot, test_slot: Slot) -> None:
    if test_slot.type is not SlotType.SPIROMETRY or test_slot.follows_slot_id != visit_slot.id:
        raise RuleViolation("that slot is not kept for the breathing test of this visit")


def _require_test_of(visit: Appointment, test: Appointment, test_slot: Slot) -> None:
    if test.paired_with != visit.id or test_slot.id != test.slot_id:
        raise RuleViolation("that is not the breathing test booked with this visit")


def book_paired_test(
    visit: Appointment,
    visit_slot: Slot,
    test_slot: Slot,
    appointment_id: str,
    now: datetime,
    hold: timedelta,
) -> Appointment:
    """Book the breathing test that goes with a new patient's visit.

    No patient chooses this slot: it is kept for the visit. The clinic's system holds
    it and books it in one step, through the same hold that every booking needs.
    """
    if not needs_a_test(visit) or visit_slot.id != visit.slot_id:
        raise RuleViolation("only a new patient's consult is booked with a breathing test")
    _require_kept_for(visit_slot, test_slot)
    test_slot.hold_for(appointment_id, now, hold)
    test_slot.book(holder_id=appointment_id, appointment_id=appointment_id, now=now)
    visit.test_to_arrange = False
    return Appointment(
        id=appointment_id,
        patient_id=visit.patient_id,
        slot_id=test_slot.id,
        type=SlotType.SPIROMETRY,
        is_new_patient=visit.is_new_patient,
        origin=visit.origin,
        paired_with=visit.id,
    )


def move_paired_test(
    test: Appointment,
    old_slot: Slot,
    new_slot: Slot,
    visit: Appointment,
    visit_slot: Slot,
    now: datetime,
    hold: timedelta,
) -> None:
    """A breathing test follows its visit, into the slot kept for the visit's new time.

    The slot it leaves is free again and stays kept for whoever takes the visit's old
    time. Checks run before anything changes.
    """
    _require_test_of(visit, test, old_slot)
    if visit_slot.id != visit.slot_id:
        raise RuleViolation("that is not the visit's current slot")
    _require_kept_for(visit_slot, new_slot)
    new_slot.hold_for(test.id, now, hold)
    new_slot.book(holder_id=test.id, appointment_id=test.id, now=now)
    old_slot.free()
    test.move_to(new_slot.id, late_new_patient=False)


def leave_test_to_arrange(test: Appointment, test_slot: Slot, visit: Appointment) -> None:
    """The visit's new time has no test slot after it.

    The test gives its slot back, and the visit is marked so that a person arranges one.
    """
    _require_test_of(visit, test, test_slot)
    test.end_with_its_visit()
    test_slot.free()
    visit.test_to_arrange = True


def end_test_with_visit(test: Appointment, test_slot: Slot, visit: Appointment) -> None:
    """A cancelled visit takes its breathing test with it.

    The slot stays kept for whoever takes the visit's time.
    """
    _require_test_of(visit, test, test_slot)
    test.end_with_its_visit()
    test_slot.free()


def release_paired_test(
    test: Appointment, test_slot: Slot, visit: Appointment, actor: Actor
) -> None:
    """The doctor says that this visit needs no breathing test.

    The test is cancelled, and its slot is no longer kept: the waitlist may have it.
    Giving up a booked test is a cancellation, so only a coordinator may do it, and
    the refusal comes before anything changes.
    """
    _require_test_of(visit, test, test_slot)
    test.cancel(actor)
    test_slot.free()
    test_slot.release_to_everyone()
    visit.test_not_needed = True
    visit.test_to_arrange = False


def release_kept_slot(
    test_slot: Slot, visit_slot: Slot, visit: Appointment, actor: Actor
) -> None:
    """The doctor says that the visit before this kept time needs no breathing test,
    and no test is booked in it. A returning patient in a new-patient time is the
    usual case. The time is no longer kept: the waitlist may have it.

    Only a coordinator may give a kept time away, and only for the visit that is
    booked before it. Every refusal comes before anything changes.
    """
    if actor is not Actor.COORDINATOR:
        raise NotPermitted("only a coordinator can give away a time kept for a breathing test")
    _require_kept_for(visit_slot, test_slot)
    if visit.slot_id != visit_slot.id or visit.status is AppointmentStatus.CANCELLED:
        raise RuleViolation("no visit is booked before that time")
    if test_slot.state not in (SlotState.OPEN, SlotState.FREED):
        raise RuleViolation("that time is in use")
    test_slot.release_to_everyone()
    visit.test_not_needed = True
    visit.test_to_arrange = False


def select_backfill_candidates(
    slot: Slot, entries: Iterable[WaitlistEntry], policy: SchedulingPolicy
) -> list[WaitlistEntry]:
    """Who should be offered a freed slot, in order.

    Anyone for whom the slot carries a warning goes last, so a late slot reaches
    a new patient only when nobody else can take it. Then priority, then first in.
    """
    eligible = [entry for entry in entries if entry.can_take(slot)]
    return sorted(
        eligible,
        key=lambda entry: (
            bool(policy.warnings_for(slot, entry.is_new_patient)),
            entry.priority,
            entry.added_at,
        ),
    )


def book_from_offer(
    offer: Offer,
    entry: WaitlistEntry,
    slot: Slot,
    policy: SchedulingPolicy,
    acknowledged: Collection[PolicyWarning],
    now: datetime,
    appointment_id: str,
) -> Appointment:
    """Turn an accepted waitlist offer into an appointment."""
    warnings = policy.warnings_for(slot, entry.is_new_patient)
    policy.require_acknowledged(slot, entry.is_new_patient, acknowledged)
    offer.require_pending(now)

    slot.book(holder_id=offer.id, appointment_id=appointment_id, now=now)
    offer.accept(now, appointment_id)
    entry.active = False
    return Appointment(
        id=appointment_id,
        patient_id=entry.patient_id,
        slot_id=slot.id,
        type=slot.type,
        is_new_patient=entry.is_new_patient,
        status=AppointmentStatus.CONFIRMED,
        origin=BookingOrigin.BACKFILL,
        late_new_patient=bool(warnings),
    )
