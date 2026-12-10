"""Clinic configuration.

Every value here is either a clinic setting or a stated assumption. Nothing in
this file is a measured fact.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import time, timedelta

from hadir.risk.domain import Signal
from hadir.scheduling.domain.slot_types import DEFAULT_SLOT_RULES, SlotType, SlotTypeRules


def _default_uplift() -> dict[Signal, float]:
    # How much outreach is expected to help, by risk signal. Invented constants (A11).
    return {
        Signal.LONG_LEAD_TIME: 1.2,
        Signal.FIRST_VISIT: 1.0,
        Signal.WEEKDAY_PATTERN: 0.9,
        Signal.PRIOR_MISSES: 0.8,
    }


@dataclass(frozen=True)
class ClinicConfig:
    clinic_name: str = "Hadir Demo Clinic"
    clinic_open: time = time(8, 0)
    clinic_close: time = time(16, 0)
    clinic_weekdays: frozenset[int] = frozenset({0, 1, 2, 3, 4, 5})  # Monday to Saturday
    slot_rules: Mapping[SlotType, SlotTypeRules] = field(
        default_factory=lambda: dict(DEFAULT_SLOT_RULES)
    )

    hold_ttl: timedelta = timedelta(minutes=10)
    offer_ttl: timedelta = timedelta(minutes=20)
    token_ttl: timedelta = timedelta(hours=24)

    risk_threshold: float = 0.30
    contact_budget: int = 15
    quiet_hours_start: time = time(21, 0)
    quiet_hours_end: time = time(8, 0)
    uplift_factors: Mapping[Signal, float] = field(default_factory=_default_uplift)

    max_identity_attempts: int = 2
    max_patient_turns: int = 12
    reason_note_max_chars: int = 200
    alternatives_limit: int = 3
    alternatives_window_days: int = 7
    # A follow-up may be a video visit only within this many days of the visit it
    # follows. The last day counts. From the clinic's consultant.
    video_follow_up_days: int = 14

    minutes_per_manual_call: int = 6  # assumption A3

    # The languages the chat speaks, the fallback first. English only for now. A
    # language is added here once the clinic's texts in it have been reviewed.
    languages: tuple[str, ...] = ("en",)

    def __post_init__(self) -> None:
        if not self.languages:
            raise ValueError("a clinic needs at least one language for its chat")

    def chat_language(self, preferred: str) -> str:
        """The language of a conversation with a patient who prefers ``preferred``.

        The patient's record keeps what they prefer. The chat uses it only if the
        clinic speaks it.
        """
        return preferred if preferred in self.languages else self.languages[0]

    def in_quiet_hours(self, moment_time: time) -> bool:
        start, end = self.quiet_hours_start, self.quiet_hours_end
        if start <= end:
            return start <= moment_time < end
        return moment_time >= start or moment_time < end  # the window crosses midnight
