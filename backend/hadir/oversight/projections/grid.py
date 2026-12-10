"""The coordinator's day grid: one card per slot.

This is a coordinator view, so it may show a patient's full name. It never
contains a date of birth or a phone number.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum

from hadir.engagement.domain.patients import PatientDirectory
from hadir.scheduling.domain.appointment import Appointment, AppointmentStatus, BookingOrigin
from hadir.scheduling.domain.slot import Slot, SlotState
from hadir.scheduling.domain.waitlist import Offer, OfferStatus
from hadir.shared.repository import InMemoryRepository


class CardState(StrEnum):
    OPEN = "OPEN"
    SCHEDULED = "SCHEDULED"
    AT_RISK = "AT_RISK"
    IN_OUTREACH = "IN_OUTREACH"
    CONFIRMED = "CONFIRMED"
    RESCHEDULED = "RESCHEDULED"
    VIDEO = "VIDEO"
    FREED = "FREED"
    OFFER_PENDING = "OFFER_PENDING"
    REFILLED = "REFILLED"
    ESCALATED = "ESCALATED"  # with a person at the clinic
    RESOLVED_BY_PERSON = "RESOLVED_BY_PERSON"  # a person at the clinic dealt with it


_FROM_STATUS = {
    AppointmentStatus.SCHEDULED: CardState.SCHEDULED,
    AppointmentStatus.AT_RISK: CardState.AT_RISK,
    AppointmentStatus.IN_OUTREACH: CardState.IN_OUTREACH,
    AppointmentStatus.CONFIRMED: CardState.CONFIRMED,
    AppointmentStatus.RESCHEDULED: CardState.RESCHEDULED,
    AppointmentStatus.CONVERTED_TO_VIDEO: CardState.VIDEO,
    AppointmentStatus.ESCALATED: CardState.ESCALATED,
    AppointmentStatus.RESOLVED_BY_PERSON: CardState.RESOLVED_BY_PERSON,
}


@dataclass(frozen=True)
class SlotCard:
    slot_id: str
    start: datetime
    end: datetime
    type: str
    resource: str
    state: CardState
    patient_name: str | None = None
    badges: tuple[str, ...] = ()
    # On a new patient's visit: the slot of the breathing test booked with it. On that
    # test: the slot of the visit. None when no test is booked with a visit.
    paired_slot_id: str | None = None
    # A coordinator can say here that the visit needs no breathing test: on a visit with
    # a test booked, on that test, and on a kept time that the visit before it leaves empty.
    can_release_test: bool = False


def build_grid(
    day: date,
    *,
    slots: InMemoryRepository[Slot],
    appointments: InMemoryRepository[Appointment],
    offers: InMemoryRepository[Offer],
    directory: PatientDirectory,
) -> list[SlotCard]:
    pending_offer_ids = {
        offer.id for offer in offers.where(lambda o: o.status is OfferStatus.PENDING)
    }
    # Each visit's breathing test, by the visit's appointment.
    tests = {
        test.paired_with: test
        for test in appointments.where(
            lambda a: a.paired_with is not None and a.status is not AppointmentStatus.CANCELLED
        )
    }
    # Each visit's kept time that nobody's test is in, by the visit's slot.
    empty_kept = {
        kept.follows_slot_id: kept
        for kept in slots.where(
            lambda s: s.kept_for_a_visit and s.state in (SlotState.OPEN, SlotState.FREED)
        )
    }
    cards = [
        _card(slot, slots, appointments, pending_offer_ids, directory, tests, empty_kept)
        for slot in slots.where(lambda s: s.start.date() == day)
    ]
    return sorted(cards, key=lambda card: (card.resource, card.start))


def _card(
    slot: Slot,
    slots: InMemoryRepository[Slot],
    appointments: InMemoryRepository[Appointment],
    pending_offer_ids: set[str],
    directory: PatientDirectory,
    tests: dict[str | None, Appointment],
    empty_kept: dict[str | None, Slot],
) -> SlotCard:
    state = CardState.OPEN
    patient_name: str | None = None
    badges: list[str] = []
    paired_slot_id: str | None = None
    can_release_test = False

    if slot.state is SlotState.BOOKED and slot.appointment_id:
        appointment = appointments.get(slot.appointment_id)
        with_visit = appointment.paired_with is not None
        if with_visit:
            # A test booked with a visit has no state of its own. It shows the visit's.
            appointment = appointments.get(appointment.paired_with)
            paired_slot_id = appointment.slot_id
            badges.append("with visit")
            can_release_test = True
        elif appointment.id in tests:
            paired_slot_id = tests[appointment.id].slot_id
            can_release_test = True
        else:
            can_release_test = slot.id in empty_kept
        state = _FROM_STATUS.get(appointment.status, CardState.SCHEDULED)
        if appointment.origin is BookingOrigin.BACKFILL:
            state = CardState.REFILLED
        patient_name = directory.display_name(appointment.patient_id)
        if not with_visit:
            if appointment.late_new_patient:
                badges.append("late new patient")
            if appointment.test_to_arrange:
                badges.append("test to arrange")
            if appointment.test_not_needed:
                badges.append("no test needed")
        if appointment.reserved_for_demo:
            badges.append("demo")
    elif slot.kept_for_a_visit and slot.state in (SlotState.OPEN, SlotState.FREED):
        # Free, and not anyone's to take: it goes with whoever takes the visit before it.
        badges.append("kept for visit")
        can_release_test = slots.get(slot.follows_slot_id).state is SlotState.BOOKED
    elif slot.state is SlotState.FREED:
        state = CardState.FREED
    elif slot.state is SlotState.HELD and slot.hold:
        if slot.hold.holder_id in pending_offer_ids:
            state = CardState.OFFER_PENDING
        else:
            badges.append("held")

    return SlotCard(
        slot_id=slot.id,
        start=slot.start,
        end=slot.end,
        type=slot.type.value,
        resource=slot.resource,
        state=state,
        patient_name=patient_name,
        badges=tuple(badges),
        paired_slot_id=paired_slot_id,
        can_release_test=can_release_test,
    )
