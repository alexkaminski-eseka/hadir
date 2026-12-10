"""The waitlist, and offers of freed slots to people on it."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time
from enum import StrEnum

from hadir.scheduling.domain.slot import Slot
from hadir.scheduling.domain.slot_types import SlotType
from hadir.shared.errors import OfferNotPending


@dataclass(frozen=True)
class AvailabilityWindow:
    date_from: date
    date_to: date
    earliest: time
    latest: time

    def covers(self, moment: datetime) -> bool:
        return (
            self.date_from <= moment.date() <= self.date_to
            and self.earliest <= moment.time() <= self.latest
        )


@dataclass
class WaitlistEntry:
    id: str
    patient_id: str
    eligible_types: frozenset[SlotType]
    windows: tuple[AvailabilityWindow, ...]
    priority: int  # lower is more urgent
    added_at: datetime
    is_new_patient: bool = False
    active: bool = True
    offered_slot_ids: set[str] = field(default_factory=set)

    def can_take(self, slot: Slot) -> bool:
        return (
            self.active
            and slot.type in self.eligible_types
            and slot.id not in self.offered_slot_ids
            and any(window.covers(slot.start) for window in self.windows)
        )


class OfferStatus(StrEnum):
    PENDING = "PENDING"
    ACCEPTED = "ACCEPTED"
    DECLINED = "DECLINED"
    EXPIRED = "EXPIRED"


@dataclass
class Offer:
    id: str
    slot_id: str
    waitlist_entry_id: str
    patient_id: str
    expires_at: datetime
    status: OfferStatus = OfferStatus.PENDING
    appointment_id: str | None = None

    def is_due(self, now: datetime) -> bool:
        return self.status is OfferStatus.PENDING and now >= self.expires_at

    def accept(self, now: datetime, appointment_id: str) -> None:
        self.require_pending(now)
        self.status = OfferStatus.ACCEPTED
        self.appointment_id = appointment_id

    def decline(self, now: datetime) -> None:
        self.require_pending(now)
        self.status = OfferStatus.DECLINED

    def expire(self) -> None:
        if self.status is OfferStatus.PENDING:
            self.status = OfferStatus.EXPIRED

    def require_pending(self, now: datetime) -> None:
        if self.status is not OfferStatus.PENDING:
            raise OfferNotPending(f"offer is {self.status.value.lower()}")
        if now >= self.expires_at:
            raise OfferNotPending("offer has expired")
