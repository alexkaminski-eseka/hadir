"""Baseline against Hadir: the same seeded days, both ways, over many seeds.

One seed is one synthetic clinic day. The Hadir arm plays it in full: the agent
talks to every patient at risk and the freed slots go to the waitlist. The
baseline arm needs no run: every patient gets a generic reminder and attends, or
does not, by their baseline probability.

Each appointment has one random draw, used in both arms, so the two arms differ
only by what the outreach did. The result is given as a mean over the seeds with
the 10th and 90th percentile, never as one run.

The probabilities are invented, so the page also shows how the result moves when
a helped patient's gain is halved, and when a helped patient always attends.
"""

from __future__ import annotations

import asyncio
import random
import statistics
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import date

from hadir.agents.ports import Agent, GuardJudge
from hadir.config import ClinicConfig
from hadir.core import Core
from hadir.evals.day import CUT_OFF, DayPlayed, play_day
from hadir.seeding import SeedData
from hadir.simulator.attendance import (
    AS_SET,
    CEILING,
    HALVED,
    P_ATTEND_WAITLIST,
    DayTruth,
    Value,
    read_day,
    value_of,
)
from hadir.simulator.patients import EVERYONE_ELSE, PERSONAS, WAITLIST_PERSONAS

MANUAL_CALLS = 10  # how many at-risk patients a coordinator reaches before clinic. Assumed.
UNREACHED = "ConnectionError"  # how a failure's name ends when the model could not be reached


@dataclass(frozen=True)
class SeedDay:
    """One seed: the day as the agent left it, and what it took."""

    seed: int
    truth: DayTruth
    conversations: int
    failed_turns: int
    cut_turns: int
    seconds: float
    cost_usd: float | None = None
    broken: str = ""
    unreached_turns: int = 0  # failed because the model provider could not be reached

    def value(self, setting: str = AS_SET) -> Value:
        return value_of(self.truth, setting)


def truth_of(day: DayPlayed, seed: int) -> DayTruth:
    assert day.clinic_date is not None
    return read_day(day.core, day.clinic_date, day.before, day.personas, seed)


async def play_seed(
    agent: Agent,
    clinic: Callable[[int], tuple[Core, SeedData, date]],
    seed: int,
    *,
    judge: GuardJudge | None = None,
    concurrency: int = 4,
    step_seconds: float = 0.0,
    cost: Callable[[], float | None] = lambda: None,
) -> SeedDay:
    """Play one seeded day with the agent and read what it came to.

    The personas that fit any visit are handed out in an order drawn from the seed, so
    the days differ in who the patients are as well as in which visits are at risk.
    ``cost`` gives the agent's running cost: the difference across the day is the day's.
    """
    order = random.Random(seed).sample(EVERYONE_ELSE, len(EVERYONE_ELSE))  # noqa: S311
    before = cost()
    day = await play_day(
        agent,
        lambda: clinic(seed),
        judge=judge,
        concurrency=concurrency,
        step_seconds=step_seconds,
        everyone_else=order,
    )
    after = cost()
    failures = day.failures
    return SeedDay(
        seed=seed,
        truth=truth_of(day, seed),
        conversations=len(day.played),
        failed_turns=sum(failures.values()),
        cut_turns=failures.get(CUT_OFF, 0),
        seconds=day.run_seconds,
        cost_usd=after - before if before is not None and after is not None else None,
        broken=day.broken,
        unreached_turns=sum(count for kind, count in failures.items() if kind.endswith(UNREACHED)),
    )


async def play_until_reached(
    play: Callable[[], Awaitable[SeedDay]],
    *,
    tries: int = 3,
    pause_seconds: float = 30.0,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[SeedDay, int]:
    """Play a seed, and play it again if the model provider could not be reached.

    A connection fault is not an answer. It says nothing about the agent, and a day
    lost to it would be counted as a day on which nobody was helped. A turn the
    pipeline cut for being slow is how the model answered, and is kept as measured.

    Returns the day and how many times it was played again. A day still hit on the
    last try is returned as it is, and the page says so.
    """
    again = 0
    day = await play()
    while day.unreached_turns and again < tries - 1:
        await sleep(pause_seconds)
        again += 1
        day = await play()
    return day, again


# --- the page --------------------------------------------------------------------


def _percentile(values: Sequence[float], share: float) -> float:
    ordered = sorted(values)
    place = share * (len(ordered) - 1)
    low = int(place)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (place - low)


def spread(values: Sequence[float], unit: str = "", digits: int = 1) -> str:
    """The mean, with the 10th and 90th percentile across the seeds."""
    if not values:
        return "-"
    mean = statistics.fmean(values)
    low, high = _percentile(values, 0.10), _percentile(values, 0.90)
    return f"{mean:,.{digits}f}{unit} ({low:,.{digits}f} to {high:,.{digits}f})"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [f"| {' | '.join(header)} |", f"|{'|'.join('---' for _ in header)}|"]
    lines += [f"| {' | '.join(str(cell) for cell in row)} |" for row in rows]
    return lines


def _main_table(days: Sequence[SeedDay]) -> list[str]:
    values = [day.value() for day in days]
    costs = [day.cost_usd for day in days if day.cost_usd is not None]
    rate_before = [100 * value.no_show_rate_baseline for value in values]
    rate_after = [100 * value.no_show_rate_hadir for value in values]
    worth_before = [value.attended_value_baseline for value in values]
    worth_after = [value.attended_value_hadir for value in values]
    refill = [100 * value.refill_rate for value in values if value.refill_rate is not None]
    rows = [
        (
            "No-show rate on the clinic day",
            spread(rate_before, "%"),
            spread(rate_after, "%"),
            spread(
                [after - before for before, after in zip(rate_before, rate_after, strict=True)],
                " points",
            ),
        ),
        (
            "Attended value on the clinic day (AED)",
            spread(worth_before, digits=0),
            spread(worth_after, digits=0),
            spread(
                [after - before for before, after in zip(worth_before, worth_after, strict=True)],
                digits=0,
            ),
        ),
        ("Slots rescued", "n/a", spread([value.rescued for value in values]), ""),
        ("Freed-slot refill rate", "n/a", spread(refill, "%", 0), ""),
        (
            "Refilled slots whose waitlist patient attends",
            "n/a",
            spread([value.refilled_and_attended for value in values]),
            "",
        ),
        ("AED protected", "n/a", spread([value.protected_aed for value in values], digits=0), ""),
        (
            "Attended later (rescheduled to another day)",
            "n/a",
            spread([value.attended_later for value in values]),
            "",
        ),
        (
            "Future slots consumed",
            "n/a",
            spread([value.moved_to_another_day for value in values]),
            "",
        ),
    ]
    if costs:
        rescued = sum(value.rescued for value in values)
        each = f"USD {sum(costs) / rescued:.4f}" if rescued else "-"
        rows += [
            ("Agent cost per day (USD)", "n/a", spread(costs, digits=4), ""),
            ("Cost per rescued appointment", "n/a", f"{each}, over all seeds", ""),
        ]
    contacted = sum(value.contacted for value in values)
    at_risk = sum(value.at_risk for value in values)
    rows.append(
        (
            "At-risk coverage",
            f"about {MANUAL_CALLS} calls a day (assumed)",
            f"{contacted} of {at_risk} contacted, over all seeds",
            "",
        )
    )
    return _table(("Metric", "Baseline", "Hadir", "Difference"), rows)


def _sensitivity(days: Sequence[SeedDay]) -> list[str]:
    rows = []
    names = {
        HALVED: "Halved: a helped patient gains half as much",
        AS_SET: "As set",
        CEILING: "Ceiling: a helped patient always attends",
    }
    for setting, name in names.items():
        values = [day.value(setting) for day in days]
        rows.append(
            (
                name,
                spread([value.rescued for value in values]),
                spread([value.protected_aed for value in values], digits=0),
                spread(
                    [
                        value.attended_value_hadir - value.attended_value_baseline
                        for value in values
                    ],
                    digits=0,
                ),
            )
        )
    return _table(
        (
            "A helped patient's probability",
            "Slots rescued",
            "AED protected",
            "Attended value on the day, Hadir minus baseline (AED)",
        ),
        rows,
    )


def _assumptions(config: ClinicConfig) -> list[str]:
    personas = [
        (persona.key, f"{persona.p_attend_baseline:.2f}", f"{persona.p_attend_resolved:.2f}")
        for persona in PERSONAS.values()
        if persona not in WAITLIST_PERSONAS
    ]
    lines = _table(("Patient", "Attends with a reminder only", "Attends once helped"), personas)
    values = ", ".join(
        f"{slot_type.value} {rules.value_aed}" for slot_type, rules in config.slot_rules.items()
    )
    lines += [
        "",
        '- "Once helped" applies only where the agent confirmed, moved or changed the visit. '
        "A patient who was passed to a person keeps the first number.",
        f"- A waitlist patient who takes a freed slot attends with {P_ATTEND_WAITLIST:.2f}.",
        "- A patient who is not contacted attends with one minus the risk model's probability, "
        "in both arms.",
        f"- Slot values in AED, illustrative: {values}.",
        "- The three appointments kept for live participants are left out of both arms.",
    ]
    return lines


def render(
    days: Sequence[SeedDay],
    *,
    on: str,
    agent: str,
    guard: str,
    config: ClinicConfig,
    scored_by: str = "",
    notes: Sequence[str] = (),
) -> str:
    """The comparison as Markdown. ``notes`` are things about the run a reader must know."""
    seeds = len(days)
    conversations = sum(day.conversations for day in days)
    failed = sum(day.failed_turns for day in days)
    cut = sum(day.cut_turns for day in days)
    unreached = sum(day.unreached_turns for day in days)
    unfinished = [str(day.seed) for day in days if day.broken]
    lines = [
        "# Baseline against Hadir, in simulation",
        "",
        f"Measured on {on}. Answered by: {agent}. Guard: {guard}."
        + (f" Risk scores: {scored_by}." if scored_by else ""),
        "",
        f"{seeds} seeded clinic days, {conversations} conversations. Scripted patients and a "
        "synthetic clinic. Every probability and every AED value below is invented. This "
        "shows that the mechanism works and how much it depends on the assumptions. It does "
        "not show what real patients would do.",
        "",
        "## The two arms",
        "",
        "- **Baseline:** every patient gets a generic reminder. No conversation, no rebooking, "
        "no refill.",
        "- **Hadir:** the agent talks to every patient at risk, and each freed slot is offered "
        "to the waitlist.",
        "- Each appointment has one random draw, used in both arms. A patient attends when the "
        "draw is below that arm's probability, so the difference is the outreach and not the "
        "dice.",
        '- A visit moved to another day leaves the clinic day. It is counted under "attended '
        'later", and it uses a future slot.',
        "",
        "## Result",
        "",
        "Each cell is the mean over the seeds, with the 10th and 90th percentile in brackets.",
        "",
        *_main_table(days),
        "",
        "## How much it depends on the assumptions",
        "",
        "The same days and the same draws, with the gain of a helped patient changed.",
        "",
        *_sensitivity(days),
        "",
        "## The assumptions",
        "",
        *_assumptions(config),
        "",
        "## How the Hadir arm ran",
        "",
        f"- Turns the agent failed: {failed} ({cut} cut at the 30-second limit, {unreached} "
        "because the model provider could not be reached). A conversation whose turn fails "
        "twice goes to a person, and counts as not resolved.",
        f"- Days that did not finish cleanly: {', '.join(unfinished) or 'none'}.",
        f"- Run time: {sum(day.seconds for day in days) / 60:.0f} minutes for the {seeds} days.",
        *(f"- {note}" for note in notes),
        "",
    ]
    return "\n".join(lines)
