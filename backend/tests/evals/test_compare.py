"""Baseline against Hadir over seeded days, with the stub in place of a model."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from hadir import seeding
from hadir.agents.ports import AgentTurn, BoundTools
from hadir.agents.stub import StubAgent
from hadir.config import ClinicConfig
from hadir.core import build_core
from hadir.evals.compare import SeedDay, play_seed, play_until_reached, render, spread
from hadir.risk.adapters.local_lr import LocalLogisticScorer
from hadir.shared.clock import FakeClock
from hadir.simulator.attendance import AS_SET, CEILING, HALVED
from tests.builders import CLINIC_DAY, NOW
from tests.world import FIXTURE_MODEL


def clinic(seed: int):
    clock = FakeClock(NOW)
    core = build_core(clock=clock, scorer=LocalLogisticScorer.from_file(clock, FIXTURE_MODEL))
    data = seeding.generate(CLINIC_DAY, booked_at=NOW, seed=seed)
    seeding.load(core, data)
    return core, data, CLINIC_DAY


def play(seed: int, agent=None, **options) -> SeedDay:
    return asyncio.run(play_seed(agent or StubAgent(), clinic, seed, **options))


@pytest.fixture(scope="module")
def days() -> list[SeedDay]:
    return [play(seed) for seed in (1, 2, 3, 4)]


def page(days: list[SeedDay]) -> str:
    return render(
        days,
        on="9 December 2026",
        agent="keyword stub (no LLM)",
        guard="rules only",
        config=ClinicConfig(),
    )


def test_the_page_names_the_risk_model_and_what_a_reader_must_know_about_the_run(
    days: list[SeedDay],
):
    told = render(
        days,
        on="9 December 2026",
        agent="keyword stub (no LLM)",
        guard="rules only",
        config=ClinicConfig(),
        scored_by="local model, file 0a1b2c3d",
        notes=["The risk model's file changed during the run."],
    )

    assert "Guard: rules only. Risk scores: local model, file 0a1b2c3d." in told
    assert "- The risk model's file changed during the run." in told
    assert "Risk scores" not in page(days) and "changed during the run" not in page(days)


def test_a_seed_gives_the_same_day_every_time_and_another_seed_another_day():
    assert play(5).truth == play(5).truth
    assert play(5).truth != play(6).truth


def test_a_seeded_day_is_a_whole_day(days: list[SeedDay]):
    for day in days:
        value = day.value()
        assert day.conversations >= 11 and not day.broken
        assert value.contacted == value.at_risk == 11
        assert value.freed >= value.refilled >= 1
        assert value.scheduled_baseline > 30
        assert day.failed_turns == 0 and day.cost_usd is None


def test_the_days_cost_is_what_the_agent_spent_during_it():
    spent = iter((0.10, 0.25))

    day = play(1, cost=lambda: next(spent))

    assert day.cost_usd == pytest.approx(0.15)


def test_an_agent_that_does_nothing_leaves_both_arms_equal():
    class Fails:
        async def reply(self, turn: AgentTurn, tools: BoundTools) -> list[str]:
            raise RuntimeError("no answer")

    day = play(1, Fails())
    value = day.value()

    assert day.failed_turns > 0 and day.cut_turns == 0
    assert (value.rescued, value.refilled, value.protected_aed) == (0, 0, 0)
    assert value.attended_value_hadir == value.attended_value_baseline
    assert value.no_show_rate_hadir == value.no_show_rate_baseline


def test_a_turn_lost_because_the_provider_could_not_be_reached_is_counted_apart():
    class ProviderConnectionError(Exception):
        pass

    class Unreachable:
        async def reply(self, turn: AgentTurn, tools: BoundTools) -> list[str]:
            raise ProviderConnectionError("no route")

    day = play(1, Unreachable())

    assert day.unreached_turns == day.failed_turns > 0
    assert play(1).unreached_turns == 0


def played_in_turn(*days: SeedDay):
    """A seed that comes out as each of ``days`` in turn, and the pauses in between."""
    left, pauses = list(days), []

    async def play_it() -> SeedDay:
        return left.pop(0)

    async def pause(seconds: float) -> None:
        pauses.append(seconds)

    return play_it, pause, pauses


def test_a_seed_hit_by_a_connection_fault_is_played_again(days: list[SeedDay]):
    """A connection fault is not an answer, and it says nothing about the agent."""
    clean = days[0]
    lost = replace(clean, failed_turns=3, unreached_turns=3)
    play_it, pause, pauses = played_in_turn(lost, lost, clean)

    day, again = asyncio.run(play_until_reached(play_it, tries=3, pause_seconds=30, sleep=pause))

    assert day is clean and again == 2
    assert pauses == [30, 30]


def test_a_seed_still_unreached_on_the_last_try_is_kept_as_it_was(days: list[SeedDay]):
    lost = replace(days[0], failed_turns=3, unreached_turns=3)
    play_it, pause, pauses = played_in_turn(lost, lost, days[0])

    day, again = asyncio.run(play_until_reached(play_it, tries=2, pause_seconds=5, sleep=pause))

    assert day is lost and again == 1 and pauses == [5]


def test_a_seed_with_a_slow_or_a_wrong_turn_is_not_played_again(days: list[SeedDay]):
    """Only the connection is excused. A cut turn is how the model answered."""
    slow = replace(days[0], failed_turns=2, cut_turns=2)
    play_it, pause, pauses = played_in_turn(slow, days[0])

    day, again = asyncio.run(play_until_reached(play_it, tries=3, pause_seconds=30, sleep=pause))

    assert day is slow and again == 0 and pauses == []


def test_a_higher_gain_for_a_helped_patient_never_rescues_fewer(days: list[SeedDay]):
    for day in days:
        halved, as_set, ceiling = (day.value(one).rescued for one in (HALVED, AS_SET, CEILING))
        assert halved <= as_set <= ceiling
        # The baseline arm is the same whatever is believed about a helped patient.
        assert day.value(HALVED).no_shows_baseline == day.value(CEILING).no_shows_baseline


def test_a_cell_is_the_mean_with_the_tenth_and_ninetieth_percentile():
    assert spread([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]) == "6.0 (2.0 to 10.0)"
    assert spread([10.0, 20.0], "%") == "15.0% (11.0 to 19.0)"
    assert spread([1200, 1800], digits=0) == "1,500 (1,260 to 1,740)"
    assert spread([]) == "-"


def test_the_page_gives_both_arms_and_the_difference(days: list[SeedDay]):
    text = page(days)

    assert "4 seeded clinic days" in text
    assert "| Metric | Baseline | Hadir | Difference |" in text
    assert "| No-show rate on the clinic day | " in text and " points (" in text
    assert "| Attended value on the clinic day (AED) | " in text
    assert "| Slots rescued | n/a | " in text
    assert "| Freed-slot refill rate | n/a | " in text
    assert "| Future slots consumed | n/a | " in text
    assert "| At-risk coverage | about 10 calls a day (assumed) | 44 of 44 contacted" in text
    # No cost is claimed where none was measured.
    assert "Agent cost per day" not in text


def test_the_page_gives_the_cost_only_when_it_was_measured(days: list[SeedDay]):
    priced = [replace(day, cost_usd=0.02) for day in days]
    rescued = sum(day.value().rescued for day in days)

    text = page(priced)

    assert "| Agent cost per day (USD) | n/a | 0.0200 (0.0200 to 0.0200) |" in text
    assert (
        f"| Cost per rescued appointment | n/a | USD {0.08 / rescued:.4f}, over all seeds |" in text
    )


def test_the_page_shows_how_the_result_moves_with_the_assumptions(days: list[SeedDay]):
    text = page(days)

    assert "## How much it depends on the assumptions" in text
    for name in ("Halved", "As set", "Ceiling"):
        assert f"| {name}" in text
    assert "| work_conflict | 0.30 | 0.90 |" in text
    assert "attends with 0.90" in text
    assert "NEW_CONSULT 600" in text


def test_the_page_says_that_the_numbers_are_invented_and_how_the_run_went(days: list[SeedDay]):
    text = page(days)

    assert "Every probability and every AED value below is invented." in text
    assert "It does not show what real patients would do." in text
    assert (
        "- Turns the agent failed: 0 (0 cut at the 30-second limit, 0 because the model "
        "provider could not be reached)."
    ) in text
    assert "- Days that did not finish cleanly: none." in text
    assert "CNRY" not in text


def test_the_page_counts_the_turns_a_kept_day_lost_to_the_connection(days: list[SeedDay]):
    lost = replace(days[0], failed_turns=5, cut_turns=1, unreached_turns=4)

    text = page([lost, *days[1:]])

    assert (
        "- Turns the agent failed: 5 (1 cut at the 30-second limit, 4 because the model "
        "provider could not be reached)."
    ) in text


def test_seeds_are_other_clinics_not_the_same_one(days: list[SeedDay]):
    first, second = ({visit.appointment_id for visit in day.truth.visits} for day in days[:2])
    assert first.isdisjoint(second)
