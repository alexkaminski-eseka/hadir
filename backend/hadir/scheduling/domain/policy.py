"""The clinic's scheduling policy.

The rules come from a consultant pulmonologist.

A new patient usually has a breathing test on the same day, straight after the
consult. A slot is kept for it. A consult late in the clinic day leaves no room
for the test and can force a second visit, and every extra visit is another
chance to miss one. That rule is soft. A late slot is ranked last and carries a
warning, but the patient can still take it once they have seen the warning and
accepted it. That acceptance is recorded outside the LLM and checked here in code.

A video visit is only for a follow-up soon after the visit it follows. That
rule is hard: nothing overrides it.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from enum import StrEnum

from hadir.scheduling.domain.slot import Slot
from hadir.scheduling.domain.slot_types import SlotType, SlotTypeRules
from hadir.shared.errors import VideoNotAllowed, WarningNotAcknowledged


class PolicyWarning(StrEnum):
    LATE_NEW_PATIENT = "LATE_NEW_PATIENT"


class Why(StrEnum):
    """Why a slot is being offered. The agent turns this into a sentence."""

    SAME_DAY_TEST = "SAME_DAY_TEST"
    EARLIEST = "EARLIEST"
    REQUESTED = "REQUESTED"
    LATE_SLOT = "LATE_SLOT"


class NoVideo(StrEnum):
    """Why a visit cannot be a video visit."""

    IN_PERSON_TYPE = "IN_PERSON_TYPE"
    NO_EARLIER_VISIT = "NO_EARLIER_VISIT"
    OUTSIDE_WINDOW = "OUTSIDE_WINDOW"


_ONLY_SOON_AFTER = (
    "a video visit is only for a follow-up within {days} days of the visit it follows"
)
_NO_VIDEO_TEXT = {
    NoVideo.IN_PERSON_TYPE: "this kind of visit has to be in person",
    NoVideo.NO_EARLIER_VISIT: (
        f"{_ONLY_SOON_AFTER}, and the clinic has no earlier visit on record for this one"
    ),
    NoVideo.OUTSIDE_WINDOW: f"{_ONLY_SOON_AFTER}, and this visit is not within those days",
}


@dataclass(frozen=True)
class RankedSlot:
    slot: Slot
    why: Why
    warnings: frozenset[PolicyWarning]


@dataclass(frozen=True)
class SchedulingPolicy:
    clinic_close: time
    rules: Mapping[SlotType, SlotTypeRules]
    video_follow_up_days: int = 14

    def late_cutoff(self) -> time:
        """Latest start that still leaves room for a consult plus a breathing test."""
        needed = self.rules[SlotType.NEW_CONSULT].minutes + self.rules[SlotType.SPIROMETRY].minutes
        closing = datetime.combine(date(2000, 1, 1), self.clinic_close)
        return (closing - timedelta(minutes=needed)).time()

    def warnings_for(self, slot: Slot, is_new_patient: bool) -> frozenset[PolicyWarning]:
        late = slot.start.time() > self.late_cutoff()
        if slot.type is SlotType.NEW_CONSULT and is_new_patient and late:
            return frozenset({PolicyWarning.LATE_NEW_PATIENT})
        return frozenset()

    def require_acknowledged(
        self, slot: Slot, is_new_patient: bool, acknowledged: Collection[PolicyWarning]
    ) -> None:
        missing = self.warnings_for(slot, is_new_patient) - set(acknowledged)
        if missing:
            names = ", ".join(sorted(warning.value for warning in missing))
            raise WarningNotAcknowledged(f"the patient has not accepted: {names}")

    def why_not_video(
        self, slot_type: SlotType, follows_visit_on: date | None, visit_day: date
    ) -> NoVideo | None:
        """Why a visit of this type cannot be a video visit on this day. None if it can.

        From the clinic's consultant: a video visit is for a follow-up within
        ``video_follow_up_days`` days of the visit it follows. The last day counts.
        A follow-up with no earlier visit on record, or one dated before the visit
        it follows, stays in person.
        """
        if not self.rules[slot_type].video_allowed:
            return NoVideo.IN_PERSON_TYPE
        if follows_visit_on is None:
            return NoVideo.NO_EARLIER_VISIT
        days_after = (visit_day - follows_visit_on).days
        if not 0 <= days_after <= self.video_follow_up_days:
            return NoVideo.OUTSIDE_WINDOW
        return None

    def require_video(
        self, slot_type: SlotType, follows_visit_on: date | None, visit_day: date
    ) -> None:
        refused = self.why_not_video(slot_type, follows_visit_on, visit_day)
        if refused is not None:
            raise VideoNotAllowed(_NO_VIDEO_TEXT[refused].format(days=self.video_follow_up_days))

    def has_same_day_test_after(self, slot: Slot, open_slots: Iterable[Slot]) -> bool:
        """Is the breathing-test slot that is kept for a visit in this slot still free?"""
        return any(other.follows_slot_id == slot.id for other in open_slots)

    def rank(
        self, candidates: Sequence[Slot], is_new_patient: bool, open_slots: Sequence[Slot]
    ) -> list[RankedSlot]:
        """Order slots for offering: paired with a same-day test first, warned slots last."""
        ranked: list[tuple[tuple[bool, bool, datetime], RankedSlot]] = []
        for slot in candidates:
            warnings = self.warnings_for(slot, is_new_patient)
            paired = (
                slot.type is SlotType.NEW_CONSULT
                and is_new_patient
                and not warnings
                and self.has_same_day_test_after(slot, open_slots)
            )
            if warnings:
                why = Why.LATE_SLOT
            elif paired:
                why = Why.SAME_DAY_TEST
            else:
                why = Why.EARLIEST
            ranked.append(
                ((bool(warnings), not paired, slot.start), RankedSlot(slot, why, warnings))
            )
        ranked.sort(key=lambda pair: pair[0])
        return [item for _, item in ranked]
