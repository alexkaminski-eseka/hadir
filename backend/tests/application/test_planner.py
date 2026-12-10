"""Who gets contacted, and in what order. Deterministic: no LLM."""

from __future__ import annotations

from dataclasses import replace
from datetime import time

import pytest

from hadir.agents.planning import plan_run, uplift_factor
from hadir.config import ClinicConfig
from hadir.risk.domain import Driver, RiskScore, Signal
from hadir.scheduling.domain.appointment import AppointmentStatus
from hadir.scheduling.domain.slot_types import SlotType
from hadir.shared.events import EventType, events_of
from tests.builders import CLINIC_DAY, NOW, at, make_appointment, make_slot
from tests.world import World

CONFIG = ClinicConfig()


def score(appointment_id: str, probability: float, *drivers: str) -> RiskScore:
    return RiskScore(
        appointment_id=appointment_id,
        probability=probability,
        drivers=tuple(Driver(name, 1.0) for name in drivers),
        scored_by="test",
        scored_at=NOW,
    )


def appointment(appointment_id: str, slot_type: SlotType):
    return make_appointment(make_slot(slot_type, at(CLINIC_DAY, 9)), appointment_id)


def plan(appointments, scores, config=CONFIG, now=NOW):
    by_id = {item.appointment_id: item for item in scores}
    return plan_run(appointments, by_id.get, config, now)


def test_ranking_is_by_expected_gain_not_by_risk_alone():
    risky_cheap = appointment("follow-up", SlotType.FOLLOW_UP)  # 0.60 x 350 = 210
    less_risky_valuable = appointment("spirometry", SlotType.SPIROMETRY)  # 0.40 x 800 = 320

    result = plan(
        [risky_cheap, less_risky_valuable], [score("follow-up", 0.60), score("spirometry", 0.40)]
    )

    assert [c.appointment_id for c in result.to_contact] == ["spirometry", "follow-up"]
    assert [c.expected_gain for c in result.to_contact] == [320.0, 210.0]


def test_signals_change_the_expected_gain():
    long_lead = appointment("long-lead", SlotType.FOLLOW_UP)
    repeat_misser = appointment("repeat", SlotType.FOLLOW_UP)

    result = plan(
        [repeat_misser, long_lead],
        [score("long-lead", 0.5, "lead_time_days"), score("repeat", 0.5, "prior_no_show_rate")],
    )

    assert [c.appointment_id for c in result.to_contact] == ["long-lead", "repeat"]
    assert uplift_factor([Signal.LONG_LEAD_TIME, Signal.PRIOR_MISSES], CONFIG) == 1.0
    assert uplift_factor([], CONFIG) == 1.0


def test_below_the_threshold_nobody_is_contacted():
    result = plan([appointment("a", SlotType.SPIROMETRY)], [score("a", 0.29)])
    assert result.at_risk == () and result.to_contact == ()


def test_the_contact_budget_caps_a_run():
    appointments = [appointment(f"apt-{n}", SlotType.FOLLOW_UP) for n in range(6)]
    scores = [score(f"apt-{n}", 0.4 + n / 100) for n in range(6)]

    result = plan(appointments, scores, replace(CONFIG, contact_budget=4))

    assert len(result.at_risk) == 6 and len(result.to_contact) == 4
    assert result.to_contact[0].appointment_id == "apt-5"  # the highest expected gain


def test_demo_appointments_are_at_risk_but_left_for_live_participants():
    demo = appointment("demo", SlotType.SPIROMETRY)
    demo.reserved_for_demo = True

    result = plan([demo], [score("demo", 0.9)])

    assert result.reserved_for_demo == ("demo",) and result.to_contact == ()


@pytest.mark.parametrize(
    "status",
    [
        status
        for status in AppointmentStatus
        if status not in (AppointmentStatus.SCHEDULED, AppointmentStatus.AT_RISK)
    ],
)
def test_appointments_already_handled_are_not_contacted_again(status):
    """That includes a visit that is with a person, and one a person has dealt with."""
    done = appointment("done", SlotType.SPIROMETRY)
    done.status = status

    assert plan([done], [score("done", 0.9)]).to_contact == ()


def test_a_breathing_test_booked_with_a_visit_is_reached_through_its_visit():
    """However risky it looks, it is not a visit of its own: no second chat about one trip."""
    visit = appointment("visit", SlotType.NEW_CONSULT)
    its_test = appointment("its-test", SlotType.SPIROMETRY)
    its_test.paired_with = visit.id

    result = plan([visit, its_test], [score("visit", 0.5), score("its-test", 0.9)])

    assert [c.appointment_id for c in result.at_risk] == ["visit"]
    assert [c.appointment_id for c in result.to_contact] == ["visit"]
    assert result.reserved_for_demo == ()


def test_nobody_is_contacted_during_quiet_hours():
    late_evening = NOW.replace(hour=22)
    early_morning = NOW.replace(hour=6)

    for moment in (late_evening, early_morning):
        result = plan([appointment("a", SlotType.SPIROMETRY)], [score("a", 0.9)], now=moment)
        assert result.blocked_by_quiet_hours and result.to_contact == ()
        assert len(result.at_risk) == 1

    assert CONFIG.in_quiet_hours(time(21, 0)) and not CONFIG.in_quiet_hours(time(8, 0))


def test_preparing_a_run_flags_the_seeded_day(world: World):
    core = world.core

    result = core.prepare_run(CLINIC_DAY, "run-1")

    assert len(result.to_contact) == 11 and len(result.reserved_for_demo) == 3
    assert not result.blocked_by_quiet_hours
    flagged = events_of(core.log, EventType.APPOINTMENT_FLAGGED_AT_RISK)
    assert len(flagged) == 14 and all(event.run_id == "run-1" for event in flagged)
    ledger = core.ledger("run-1")
    assert ledger.at_risk == 14
    assert ledger.at_risk_value_aed == sum(event.payload["value_at_risk"] for event in flagged)
    gains = [contact.expected_gain for contact in result.to_contact]
    assert gains == sorted(gains, reverse=True)
