"""The local risk scorer and the signals an agent may see."""

from __future__ import annotations

import json

import pytest

from hadir.risk.adapters.local_lr import DEFAULT_MODEL_PATH, LocalLogisticScorer
from hadir.risk.domain import AppointmentFeatures, Driver, Signal, signals_from
from hadir.shared.clock import FakeClock
from tests.builders import NOW
from tests.world import FIXTURE_MODEL


@pytest.fixture
def scorer() -> LocalLogisticScorer:
    return LocalLogisticScorer.from_file(FakeClock(NOW), FIXTURE_MODEL)


def features(**overrides) -> AppointmentFeatures:
    base = {
        "appointment_id": "apt-1",
        "age": 40,
        "lead_time_days": 5,
        "weekday": 2,
        "prior_appointments": 3,
        "prior_no_show_rate": 0.0,
    }
    return AppointmentFeatures(**{**base, **overrides})


def test_scores_are_probabilities(scorer):
    (score,) = scorer.score([features()])
    assert 0.0 < score.probability < 1.0
    assert score.scored_at == NOW


def test_longer_lead_times_and_earlier_misses_raise_the_score(scorer):
    base, long_lead, misser = scorer.score(
        [features(), features(lead_time_days=45), features(prior_no_show_rate=0.6)]
    )
    assert long_lead.probability > base.probability
    assert misser.probability > base.probability


def test_drivers_are_the_strongest_upward_pushes(scorer):
    (score,) = scorer.score([features(lead_time_days=45, prior_no_show_rate=0.6)])

    assert [d.name for d in score.drivers[:2]] == ["lead_time_days", "prior_no_show_rate"]
    assert len(score.drivers) <= 3
    assert all(d.strength > 0 for d in score.drivers)
    strengths = [d.strength for d in score.drivers]
    assert strengths == sorted(strengths, reverse=True)


def test_age_is_used_by_the_model_but_never_becomes_a_signal(scorer):
    young, old = scorer.score([features(age=20), features(age=80)])
    assert young.probability != old.probability
    assert "age" in [d.name for d in young.drivers]

    drivers = [Driver("age", 0.9), Driver("prior_appointments", 0.5), Driver("lead_time_days", 0.4)]
    assert signals_from(drivers) == [Signal.LONG_LEAD_TIME]


def test_a_first_visit_is_a_signal(scorer):
    (score,) = scorer.score([features(prior_appointments=0, lead_time_days=50)])
    assert Signal.FIRST_VISIT in signals_from(score.drivers)


def test_the_placeholder_model_says_that_it_is_one(scorer):
    assert scorer.is_placeholder
    assert "placeholder" in scorer.name


def test_an_incomplete_model_file_is_rejected():
    with pytest.raises(ValueError, match="incomplete"):
        LocalLogisticScorer({"numeric": {}, "intercept": 0.0}, FakeClock(NOW))


def test_the_shipped_model_file_loads():
    """Whatever `make train` has written, the app must still be able to read it."""
    model = json.loads(DEFAULT_MODEL_PATH.read_text(encoding="utf-8"))
    (score,) = LocalLogisticScorer(model, FakeClock(NOW)).score([features()])
    assert 0.0 < score.probability < 1.0
