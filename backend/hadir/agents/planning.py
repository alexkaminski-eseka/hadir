"""Deciding who to contact. Deterministic: no LLM is involved.

Appointments are ranked by expected gain, not by risk alone:

    expected_gain = p_no_show x slot_value x uplift_factor(signals)

A risky, low-value slot can rank below a moderately risky, high-value one, and
a patient whose risk outreach is unlikely to change ranks lower still.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime

from hadir.config import ClinicConfig
from hadir.risk.domain import RiskScore, Signal, signals_from
from hadir.scheduling.domain.appointment import Appointment, AppointmentStatus

CONTACTABLE = (AppointmentStatus.SCHEDULED, AppointmentStatus.AT_RISK)


@dataclass(frozen=True)
class PlannedContact:
    appointment_id: str
    probability: float
    value_aed: int
    expected_gain: float


@dataclass(frozen=True)
class RunPlan:
    at_risk: tuple[PlannedContact, ...]
    to_contact: tuple[PlannedContact, ...]
    reserved_for_demo: tuple[str, ...]
    blocked_by_quiet_hours: bool


def uplift_factor(signals: Iterable[Signal], config: ClinicConfig) -> float:
    factors = [config.uplift_factors.get(signal, 1.0) for signal in signals]
    return sum(factors) / len(factors) if factors else 1.0


def plan_run(
    appointments: Iterable[Appointment],
    score_for: Callable[[str], RiskScore | None],
    config: ClinicConfig,
    now: datetime,
) -> RunPlan:
    at_risk: list[PlannedContact] = []
    reserved: list[str] = []
    for appointment in appointments:
        if appointment.paired_with is not None:
            continue  # a breathing test booked with a visit is reached through that visit
        score = score_for(appointment.id)
        if score is None or score.probability < config.risk_threshold:
            continue
        if appointment.reserved_for_demo:
            reserved.append(appointment.id)  # shown as at risk, claimed by a live participant
            continue
        if appointment.status not in CONTACTABLE:
            continue
        value = config.slot_rules[appointment.type].value_aed
        gain = score.probability * value * uplift_factor(signals_from(score.drivers), config)
        at_risk.append(PlannedContact(appointment.id, score.probability, value, round(gain, 2)))

    at_risk.sort(key=lambda contact: (-contact.expected_gain, contact.appointment_id))
    quiet = config.in_quiet_hours(now.time())
    to_contact = () if quiet else tuple(at_risk[: config.contact_budget])
    return RunPlan(
        at_risk=tuple(at_risk),
        to_contact=to_contact,
        reserved_for_demo=tuple(reserved),
        blocked_by_quiet_hours=quiet,
    )
