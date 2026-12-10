"""Small builders shared by the tests."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

from hadir.scheduling.domain.appointment import Appointment
from hadir.scheduling.domain.policy import SchedulingPolicy
from hadir.scheduling.domain.slot import Slot
from hadir.scheduling.domain.slot_types import DEFAULT_SLOT_RULES, SlotType
from hadir.scheduling.domain.waitlist import AvailabilityWindow, WaitlistEntry
from hadir.shared.clock import CLINIC_TZ

NOW = datetime(2026, 12, 8, 14, 0, tzinfo=CLINIC_TZ)  # Tuesday afternoon
CLINIC_DAY = date(2026, 12, 9)  # Wednesday
TTL = timedelta(minutes=10)

POLICY = SchedulingPolicy(clinic_close=time(16, 0), rules=DEFAULT_SLOT_RULES)


def at(day: date, hour: int, minute: int = 0) -> datetime:
    return datetime.combine(day, time(hour, minute), tzinfo=CLINIC_TZ)


def make_slot(
    slot_type: SlotType,
    start: datetime,
    slot_id: str | None = None,
    resource: str = "Room 1",
    follows: Slot | None = None,
) -> Slot:
    return Slot(
        id=slot_id or f"slot-{slot_type.value}-{start:%d%H%M}",
        start=start,
        type=slot_type,
        minutes=DEFAULT_SLOT_RULES[slot_type].minutes,
        resource=resource,
        follows_slot_id=follows.id if follows else None,
    )


def kept_after(consult: Slot) -> Slot:
    """The breathing-test slot that is kept for the visit in this consult slot."""
    return make_slot(SlotType.SPIROMETRY, consult.end, f"test-after-{consult.id}", follows=consult)


def booked(slot: Slot, appointment_id: str) -> Slot:
    """Put a slot into the booked state through the normal hold-then-book path."""
    slot.hold_for(appointment_id, NOW, TTL)
    slot.book(appointment_id, appointment_id, NOW)
    return slot


def make_appointment(
    slot: Slot,
    appointment_id: str = "apt-1",
    patient_id: str = "pat-1",
    is_new_patient: bool | None = None,
    follows_visit_on: date | None = None,
) -> Appointment:
    if is_new_patient is None:
        is_new_patient = slot.type is SlotType.NEW_CONSULT
    return Appointment(
        id=appointment_id,
        patient_id=patient_id,
        slot_id=slot.id,
        type=slot.type,
        is_new_patient=is_new_patient,
        follows_visit_on=follows_visit_on,
    )


def make_entry(
    entry_id: str,
    types: set[SlotType],
    *,
    priority: int = 5,
    added_minutes_ago: int = 60,
    is_new_patient: bool = False,
    day: date = CLINIC_DAY,
    earliest: time = time(8, 0),
    latest: time = time(16, 0),
) -> WaitlistEntry:
    return WaitlistEntry(
        id=entry_id,
        patient_id=f"pat-{entry_id}",
        eligible_types=frozenset(types),
        windows=(AvailabilityWindow(day, day, earliest, latest),),
        priority=priority,
        added_at=NOW - timedelta(minutes=added_minutes_ago),
        is_new_patient=is_new_patient,
    )
