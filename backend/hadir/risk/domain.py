"""Risk scores and the signals an agent is allowed to see.

The model's probability stays inside the application. An agent only ever sees
signals: short, actionable hints about why an appointment is at risk. Age is
used by the model but never becomes a signal.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum


class Signal(StrEnum):
    LONG_LEAD_TIME = "LONG_LEAD_TIME"
    PRIOR_MISSES = "PRIOR_MISSES"
    FIRST_VISIT = "FIRST_VISIT"
    WEEKDAY_PATTERN = "WEEKDAY_PATTERN"


@dataclass(frozen=True)
class AppointmentFeatures:
    appointment_id: str
    age: int
    lead_time_days: int
    weekday: int  # Monday is 0
    prior_appointments: int
    prior_no_show_rate: float


@dataclass(frozen=True)
class Driver:
    """A model feature that pushed this score up, and by how much."""

    name: str
    strength: float


@dataclass(frozen=True)
class RiskScore:
    appointment_id: str
    probability: float
    drivers: tuple[Driver, ...]
    scored_by: str
    scored_at: datetime


# Only actionable, non-sensitive drivers map to a signal.
_DRIVER_TO_SIGNAL = {
    "lead_time_days": Signal.LONG_LEAD_TIME,
    "prior_no_show_rate": Signal.PRIOR_MISSES,
    "first_visit": Signal.FIRST_VISIT,
    "weekday": Signal.WEEKDAY_PATTERN,
}


def signals_from(drivers: Iterable[Driver]) -> list[Signal]:
    signals: list[Signal] = []
    for driver in drivers:
        signal = _DRIVER_TO_SIGNAL.get(driver.name)
        if signal is not None and signal not in signals:
            signals.append(signal)
    return signals
