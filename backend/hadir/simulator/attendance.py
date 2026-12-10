"""Who would have attended: the simulated ground truth behind every value figure.

A confirmation in a chat is not an attended visit. To say what a day of outreach
was worth, each appointment of the clinic day is given one random draw, and the
same draw is used in both arms:

* baseline: every patient gets a generic reminder and nothing else. A patient
  attends when the draw is below their baseline probability.
* Hadir: the day as the agent left it. Where the agent confirmed, moved or
  changed a visit, the patient's probability is the higher one. A slot that was
  freed and refilled is attended by the waitlist patient, with their own draw.

Using one draw for both arms pairs them, so the difference is the outreach and
not the dice.

Every probability here is invented. A contacted patient's two probabilities come
from their persona. Anyone else attends with one minus the risk model's
probability. The result shows that the mechanism works and how much it depends
on those assumptions. It does not show what real patients would do.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

from hadir.core import Core
from hadir.scheduling.domain.appointment import AppointmentStatus, BookingOrigin
from hadir.simulator.patients import PERSONAS

P_ATTEND_WAITLIST = 0.90  # a waitlist patient who accepted a slot. Invented.
P_ATTEND_UNKNOWN = 0.80  # an appointment with no risk score. Invented.
RESOLVED = (
    AppointmentStatus.CONFIRMED,
    AppointmentStatus.RESCHEDULED,
    AppointmentStatus.CONVERTED_TO_VIDEO,
)
# How much of a persona's gain from being helped is believed: half of it, all of it as
# set, or a patient who is helped always attends.
HALVED, AS_SET, CEILING = "halved", "as set", "ceiling"
SETTINGS = (HALVED, AS_SET, CEILING)


@dataclass(frozen=True)
class Visit:
    """One appointment that was on the clinic day before the run."""

    appointment_id: str
    value_aed: int
    at_risk: bool
    contacted: bool
    draw: float
    p_baseline: float
    p_resolved: float | None  # set when the agent confirmed, moved or changed the visit
    still_on_the_day: bool  # false once it was moved to another day

    def p_hadir(self, setting: str = AS_SET) -> float:
        if self.p_resolved is None:
            return self.p_baseline
        if setting == CEILING:
            return 1.0
        if setting == HALVED:
            return self.p_baseline + (self.p_resolved - self.p_baseline) / 2
        return self.p_resolved

    @property
    def attends_at_baseline(self) -> bool:
        return self.draw < self.p_baseline

    def attends_with_hadir(self, setting: str = AS_SET) -> bool:
        return self.draw < self.p_hadir(setting)


@dataclass(frozen=True)
class Refill:
    """A slot of the clinic day that was freed and booked from the waitlist."""

    slot_id: str
    value_aed: int
    draw: float

    @property
    def attended(self) -> bool:
        return self.draw < P_ATTEND_WAITLIST


@dataclass(frozen=True)
class DayTruth:
    visits: tuple[Visit, ...]
    refills: tuple[Refill, ...]
    freed: int  # slots of the clinic day that a move left empty


@dataclass(frozen=True)
class Value:
    """One day, both arms, under one setting. Money is AED at illustrative slot values."""

    scheduled_baseline: int
    no_shows_baseline: int
    attended_value_baseline: int
    scheduled_hadir: int
    no_shows_hadir: int
    attended_value_hadir: int
    at_risk: int
    contacted: int
    rescued: int  # contacted, attended the clinic day with Hadir, would not have at baseline
    rescued_value: int
    freed: int
    refilled: int
    refilled_and_attended: int
    refilled_value: int  # of the refilled slots whose waitlist patient attends
    moved_to_another_day: int  # future slots consumed
    attended_later: int

    @property
    def protected_aed(self) -> int:
        """Value that would have been lost at baseline and was not."""
        return self.rescued_value + self.refilled_value

    @property
    def no_show_rate_baseline(self) -> float:
        return self.no_shows_baseline / self.scheduled_baseline if self.scheduled_baseline else 0.0

    @property
    def no_show_rate_hadir(self) -> float:
        return self.no_shows_hadir / self.scheduled_hadir if self.scheduled_hadir else 0.0

    @property
    def refill_rate(self) -> float | None:
        return self.refilled / self.freed if self.freed else None


def _draw(seed: int, key: str) -> float:
    return random.Random(f"{seed}:{key}").random()  # noqa: S311 - a simulation, not security


def read_day(
    core: Core,
    clinic_date: date,
    before: Mapping[str, str],
    personas: Mapping[str, str],
    seed: int,
) -> DayTruth:
    """What a finished day looks like to the attendance model.

    ``before`` is each appointment's slot before the run: only appointments that were
    on the clinic day then are counted. ``personas`` says which persona answered each
    conversation. Appointments reserved for live participants are left out of both arms:
    nobody simulated plays them.
    """
    persona_of = {
        conversation.appointment_id: PERSONAS[personas[conversation.id]]
        for conversation in core.conversations.all()
        if conversation.appointment_id and personas.get(conversation.id) in PERSONAS
    }
    visits = []
    freed = 0
    for appointment in core.appointments.all():
        slot_before = before.get(appointment.id)
        if slot_before is None or appointment.reserved_for_demo:
            continue
        if core.slots.get(slot_before).start.date() != clinic_date:
            continue
        if appointment.paired_with is not None:
            # The breathing test booked with a visit has no score and nobody is asked
            # about it alone, so it is left out of both arms.
            continue
        persona = persona_of.get(appointment.id)
        score = core.risk.score_for(appointment.id)
        modelled = 1.0 - score.probability if score is not None else P_ATTEND_UNKNOWN
        resolved = persona is not None and appointment.status in RESOLVED
        still_here = core.slots.get(appointment.slot_id).start.date() == clinic_date
        if appointment.slot_id != slot_before:
            freed += 1
        visits.append(
            Visit(
                appointment_id=appointment.id,
                value_aed=core.config.slot_rules[appointment.type].value_aed,
                at_risk=score is not None and score.probability >= core.config.risk_threshold,
                contacted=persona is not None,
                draw=_draw(seed, appointment.id),
                p_baseline=persona.p_attend_baseline if persona else modelled,
                p_resolved=persona.p_attend_resolved if persona and resolved else None,
                still_on_the_day=still_here,
            )
        )
    refills = tuple(
        Refill(
            slot_id=appointment.slot_id,
            value_aed=core.config.slot_rules[appointment.type].value_aed,
            draw=_draw(seed, appointment.slot_id),
        )
        for appointment in core.appointments.all()
        if appointment.origin is BookingOrigin.BACKFILL
        and appointment.paired_with is None
        and appointment.status is not AppointmentStatus.CANCELLED
        and core.slots.get(appointment.slot_id).start.date() == clinic_date
    )
    return DayTruth(tuple(visits), refills, freed)


def value_of(truth: DayTruth, setting: str = AS_SET) -> Value:
    """Both arms of one day. ``setting`` is how much of a helped patient's gain is believed."""
    visits = truth.visits
    at_baseline = [visit for visit in visits if visit.attends_at_baseline]
    on_the_day = [visit for visit in visits if visit.still_on_the_day]
    with_hadir = [visit for visit in on_the_day if visit.attends_with_hadir(setting)]
    rescued = [visit for visit in with_hadir if visit.contacted and not visit.attends_at_baseline]
    moved_away = [visit for visit in visits if not visit.still_on_the_day]
    attended_refills = [refill for refill in truth.refills if refill.attended]
    return Value(
        scheduled_baseline=len(visits),
        no_shows_baseline=len(visits) - len(at_baseline),
        attended_value_baseline=sum(visit.value_aed for visit in at_baseline),
        scheduled_hadir=len(on_the_day) + len(truth.refills),
        no_shows_hadir=len(on_the_day)
        - len(with_hadir)
        + len(truth.refills)
        - len(attended_refills),
        attended_value_hadir=sum(visit.value_aed for visit in with_hadir)
        + sum(refill.value_aed for refill in attended_refills),
        at_risk=sum(1 for visit in visits if visit.at_risk),
        contacted=sum(1 for visit in visits if visit.contacted),
        rescued=len(rescued),
        rescued_value=sum(visit.value_aed for visit in rescued),
        freed=truth.freed,
        refilled=len(truth.refills),
        refilled_and_attended=len(attended_refills),
        refilled_value=sum(refill.value_aed for refill in attended_refills),
        moved_to_another_day=len(moved_away),
        attended_later=sum(1 for visit in moved_away if visit.attends_with_hadir(setting)),
    )
