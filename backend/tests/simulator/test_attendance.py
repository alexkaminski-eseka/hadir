"""Simulated attendance: one draw for each appointment, used in both arms.

Every probability here is invented. These tests pin the arithmetic, not a result.
"""

from __future__ import annotations

import asyncio

import pytest

from hadir.agents.ports import AgentTurn, BoundTools
from hadir.agents.stub import StubAgent
from hadir.evals.day import DayPlayed, play_day
from hadir.scheduling.domain.appointment import AppointmentStatus
from hadir.simulator.attendance import (
    AS_SET,
    CEILING,
    HALVED,
    P_ATTEND_WAITLIST,
    DayTruth,
    Refill,
    Visit,
    read_day,
    value_of,
)
from hadir.simulator.patients import PERSONAS, WORK_CONFLICT
from tests.builders import CLINIC_DAY
from tests.world import make_world

SEED = 7


def clinic():
    world = make_world()
    return world.core, world.data, CLINIC_DAY


@pytest.fixture(scope="module")
def day() -> DayPlayed:
    return asyncio.run(play_day(StubAgent(), clinic))


def truth_of(day: DayPlayed, seed: int = SEED) -> DayTruth:
    return read_day(day.core, CLINIC_DAY, day.before, day.personas, seed)


def visit(draw: float, **changes) -> Visit:
    fields = {
        "appointment_id": "apt",
        "value_aed": 800,
        "at_risk": True,
        "contacted": True,
        "draw": draw,
        "p_baseline": 0.30,
        "p_resolved": 0.90,
        "still_on_the_day": True,
    }
    return Visit(**{**fields, **changes})


# --- one appointment -------------------------------------------------------------


def test_a_helped_patient_attends_with_the_higher_probability():
    helped = visit(0.50)

    assert not helped.attends_at_baseline
    assert helped.attends_with_hadir()
    assert helped.p_hadir() == 0.90


def test_a_patient_the_agent_did_not_help_keeps_the_baseline_in_both_arms():
    passed_on = visit(0.50, p_resolved=None)

    assert passed_on.p_hadir() == passed_on.p_hadir(CEILING) == 0.30
    assert not passed_on.attends_at_baseline and not passed_on.attends_with_hadir()


def test_the_three_settings_change_only_the_gain_of_a_helped_patient():
    helped = visit(0.50)

    assert helped.p_hadir(HALVED) == pytest.approx(0.60)
    assert helped.p_hadir(AS_SET) == 0.90
    assert helped.p_hadir(CEILING) == 1.0
    assert visit(0.95).attends_with_hadir(CEILING) and not visit(0.95).attends_with_hadir()


# --- one day, both arms ------------------------------------------------------------


def test_a_slot_is_rescued_when_a_contacted_patient_attends_who_would_not_have():
    truth = DayTruth(
        visits=(
            visit(0.50),  # rescued
            visit(0.10),  # attends either way
            visit(0.95),  # misses either way
            visit(0.50, p_resolved=None),  # not helped, misses
            visit(0.50, contacted=False, at_risk=False, p_baseline=0.80, p_resolved=None),
        ),
        refills=(),
        freed=0,
    )

    value = value_of(truth)

    assert (value.scheduled_baseline, value.no_shows_baseline) == (5, 3)
    assert (value.scheduled_hadir, value.no_shows_hadir) == (5, 2)
    assert (value.rescued, value.rescued_value) == (1, 800)
    assert (value.at_risk, value.contacted) == (4, 4)
    assert value.attended_value_baseline == 1600 and value.attended_value_hadir == 2400
    assert value.no_show_rate_baseline == 0.6 and value.no_show_rate_hadir == 0.4
    assert value.protected_aed == 800
    assert value.refill_rate is None  # nothing was freed, so there is no rate


def test_a_visit_moved_to_another_day_leaves_the_clinic_day_and_uses_a_future_slot():
    moved = visit(0.50, still_on_the_day=False)
    truth = DayTruth(visits=(moved, visit(0.10)), refills=(), freed=1)

    value = value_of(truth)

    assert (value.scheduled_baseline, value.scheduled_hadir) == (2, 1)
    assert value.rescued == 0  # it is not attended on the clinic day
    assert (value.moved_to_another_day, value.attended_later) == (1, 1)
    assert value.attended_value_hadir == 800
    assert value.refill_rate == 0.0


def test_a_refilled_slot_counts_when_the_waitlist_patient_attends():
    moved = visit(0.50, still_on_the_day=False)
    comes = Refill("slt_1", 800, draw=0.20)
    stays_away = Refill("slt_2", 350, draw=0.95)
    truth = DayTruth(visits=(moved,), refills=(comes, stays_away), freed=2)

    value = value_of(truth)

    assert comes.attended and not stays_away.attended
    assert 0.20 < P_ATTEND_WAITLIST < 0.95
    assert (value.refilled, value.refilled_and_attended, value.refilled_value) == (2, 1, 800)
    assert (value.scheduled_hadir, value.no_shows_hadir) == (2, 1)
    assert value.attended_value_hadir == 800
    assert value.protected_aed == 800
    assert value.refill_rate == 1.0


# --- reading a finished day --------------------------------------------------------


def test_a_day_is_read_without_the_appointments_kept_for_live_participants(day: DayPlayed):
    truth = truth_of(day)
    on_the_day = [
        appointment
        for appointment in day.core.appointments.all()
        if appointment.id in day.before
        and appointment.paired_with is None  # a test booked with a visit is in neither arm
        and day.core.slots.get(day.before[appointment.id]).start.date() == CLINIC_DAY
    ]

    assert len(truth.visits) == len(on_the_day) - 3
    assert sum(1 for one in truth.visits if one.contacted) == 11
    assert sum(1 for one in truth.visits if one.at_risk) == 11
    assert (truth.freed, len(truth.refills)) == (3, 3)


def test_a_contacted_patient_has_the_probabilities_of_their_persona(day: DayPlayed):
    truth = truth_of(day)
    conversation = next(one.conversation for one in day.played if one.case.key == WORK_CONFLICT.key)
    moved = next(one for one in truth.visits if one.appointment_id == conversation.appointment_id)

    assert moved.p_baseline == WORK_CONFLICT.p_attend_baseline == 0.30
    assert moved.p_resolved == WORK_CONFLICT.p_attend_resolved == 0.90
    assert moved.value_aed > 0


def test_only_a_visit_the_agent_confirmed_moved_or_changed_counts_as_helped(day: DayPlayed):
    truth = truth_of(day)
    status = {a.id: a.status for a in day.core.appointments.all()}
    helped = {one.appointment_id for one in truth.visits if one.p_resolved is not None}

    assert len(helped) == 6  # what the ledger calls resolved
    assert {status[appointment_id] for appointment_id in helped} <= {
        AppointmentStatus.CONFIRMED,
        AppointmentStatus.RESCHEDULED,
        AppointmentStatus.CONVERTED_TO_VIDEO,
    }
    escalated = [one for one in truth.visits if one.contacted and one.p_resolved is None]
    assert len(escalated) == 5


def test_a_visit_a_person_dealt_with_is_not_helped_and_a_result_kept_through_it_is():
    """No coordinator acts in a simulated day. This is what one would change."""
    world = make_world()
    core = world.core
    before = {appointment.id: appointment.slot_id for appointment in core.appointments.all()}
    dealt_with, kept = [
        appointment
        for appointment in core.appointments.all()
        if not appointment.reserved_for_demo
        and world.slot_of(appointment).start.date() == CLINIC_DAY
    ][:2]
    personas = {}
    for appointment in (dealt_with, kept):
        conversation = world.start_verified(appointment)
        personas[conversation.id] = WORK_CONFLICT.key
        if appointment is kept:
            assert core.outreach_tools.confirm_appointment(conversation.id)["ok"]
        stopped = core.outreach_tools.escalate(
            conversation.id, "AGENT_UNCERTAIN", "Not sure what the patient wants.", "Call."
        )
        core.coordinator.resolve(stopped["escalation_id"], "RESOLVED")

    truth = read_day(core, CLINIC_DAY, before, personas, SEED)
    visits = {one.appointment_id: one for one in truth.visits}

    # A person dealt with it: no gain is claimed for the agent, as while it was with a person.
    assert dealt_with.status is AppointmentStatus.RESOLVED_BY_PERSON
    assert visits[dealt_with.id].contacted and visits[dealt_with.id].p_resolved is None
    # Confirmed by the patient before the hand-over: confirmed again, so it counts as helped.
    assert kept.status is AppointmentStatus.CONFIRMED
    assert visits[kept.id].p_resolved == WORK_CONFLICT.p_attend_resolved


def test_a_patient_who_was_not_contacted_attends_by_the_risk_model(day: DayPlayed):
    truth = truth_of(day)
    quiet = next(one for one in truth.visits if not one.contacted)
    score = day.core.risk.score_for(quiet.appointment_id)

    assert quiet.p_baseline == pytest.approx(1 - score.probability)
    assert quiet.p_resolved is None and not quiet.at_risk


def test_the_draws_are_the_same_for_one_seed_and_differ_for_another(day: DayPlayed):
    first, again, other = truth_of(day, 7), truth_of(day, 7), truth_of(day, 8)

    assert first == again
    assert [one.draw for one in first.visits] != [one.draw for one in other.visits]
    assert all(0 <= one.draw < 1 for one in first.visits)


def test_the_baseline_arm_does_not_depend_on_what_the_agent_did(day: DayPlayed):
    """One draw for both arms: an agent that fails every turn leaves the baseline as it was."""

    class Fails:
        async def reply(self, turn: AgentTurn, tools: BoundTools) -> list[str]:
            raise RuntimeError("no answer")

    nothing_done = asyncio.run(play_day(Fails(), clinic))
    with_the_stub, without = value_of(truth_of(day)), value_of(truth_of(nothing_done))

    assert without.no_shows_baseline == with_the_stub.no_shows_baseline
    assert without.attended_value_baseline == with_the_stub.attended_value_baseline
    # An agent that does nothing protects nothing: its arm is the baseline.
    assert (without.rescued, without.refilled, without.protected_aed) == (0, 0, 0)
    assert without.attended_value_hadir == without.attended_value_baseline
    assert with_the_stub.protected_aed > 0


def test_every_persona_of_a_day_has_both_probabilities():
    for persona in PERSONAS.values():
        assert 0 < persona.p_attend_baseline <= persona.p_attend_resolved <= 1, persona.key
