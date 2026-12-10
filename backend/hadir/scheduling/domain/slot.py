"""A bookable slot and its hold.

States: OPEN -> HELD -> BOOKED, and BOOKED -> FREED -> HELD -> BOOKED.
FREED means "open again after being booked", which the grid and the ledger show
differently from a slot that was never taken.

A breathing-test slot can be kept for the visit in another slot: the test a new
patient usually has straight after the consult. While it is kept, nobody else is
offered it. It stops being kept when the doctor says the visit needs no test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum

from hadir.scheduling.domain.slot_types import SlotType
from hadir.shared.errors import HoldExpired, RuleViolation


class SlotState(StrEnum):
    OPEN = "OPEN"
    HELD = "HELD"
    BOOKED = "BOOKED"
    FREED = "FREED"


@dataclass(frozen=True)
class Hold:
    holder_id: str
    expires_at: datetime


@dataclass
class Slot:
    id: str
    start: datetime
    type: SlotType
    minutes: int
    resource: str  # the clinician or room
    state: SlotState = SlotState.OPEN
    hold: Hold | None = None
    appointment_id: str | None = None
    # Kept for the breathing test of the visit in that slot. None for any other slot.
    follows_slot_id: str | None = None
    _state_before_hold: SlotState = field(default=SlotState.OPEN, repr=False)

    @property
    def end(self) -> datetime:
        return self.start + timedelta(minutes=self.minutes)

    @property
    def kept_for_a_visit(self) -> bool:
        return self.follows_slot_id is not None

    def is_available(self, now: datetime) -> bool:
        self.expire_hold_if_due(now)
        return self.state in (SlotState.OPEN, SlotState.FREED)

    def expire_hold_if_due(self, now: datetime) -> bool:
        """Drop a hold that has run out. Returns True if one was dropped."""
        if self.state is SlotState.HELD and self.hold and now >= self.hold.expires_at:
            self._drop_hold()
            return True
        return False

    def hold_for(self, holder_id: str, now: datetime, ttl: timedelta) -> None:
        self.expire_hold_if_due(now)
        if self.state is SlotState.HELD and self.hold and self.hold.holder_id == holder_id:
            self.hold = Hold(holder_id, now + ttl)  # the same holder may extend
            return
        if self.state not in (SlotState.OPEN, SlotState.FREED):
            raise RuleViolation("slot is not available")
        self._state_before_hold = self.state
        self.state = SlotState.HELD
        self.hold = Hold(holder_id, now + ttl)

    def release_hold(self, holder_id: str) -> None:
        if self.state is not SlotState.HELD or self.hold is None:
            return
        if self.hold.holder_id != holder_id:
            raise RuleViolation("slot is held by someone else")
        self._drop_hold()

    def book(self, holder_id: str, appointment_id: str, now: datetime) -> None:
        """Turn a live hold into a booking. Only the holder can do this."""
        if self.state is SlotState.BOOKED:
            raise RuleViolation("slot is already booked")
        if self.state is not SlotState.HELD or self.hold is None:
            raise RuleViolation("slot must be held before it is booked")
        if self.hold.holder_id != holder_id:
            raise RuleViolation("slot is held by someone else")
        if now >= self.hold.expires_at:
            self._drop_hold()
            raise HoldExpired("the hold on this slot has expired")
        self.state = SlotState.BOOKED
        self.appointment_id = appointment_id
        self.hold = None

    def free(self) -> None:
        if self.state is not SlotState.BOOKED:
            raise RuleViolation("only a booked slot can be freed")
        self.state = SlotState.FREED
        self.appointment_id = None

    def release_to_everyone(self) -> None:
        """The visit this slot was kept for needs no test. Anyone may be offered it now."""
        self.follows_slot_id = None

    def _drop_hold(self) -> None:
        self.state = self._state_before_hold
        self.hold = None
