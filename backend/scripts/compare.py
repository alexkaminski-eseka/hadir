"""Baseline against Hadir over many seeded days, written up as one page.

Run from the backend folder:

    uv run python scripts/compare.py --agent stub --out stub-value.md     no model
    uv run --env-file ../.env python scripts/compare.py                   the agent set in .env

One seed is one synthetic clinic day. The Hadir arm plays it in full with the
agent. The baseline arm is every patient with a generic reminder only. The same
random draw decides both arms for each appointment.

Every probability and every AED value is invented. The page shows that the
mechanism works and how much it depends on the assumptions. With the LLM agent
every turn is at least one paid model call: 20 days are about 300 conversations.

A seed in which the model provider could not be reached is played again, and
the page says so. If it still cannot be reached, the run stops with exit code 2
and writes no page.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import Awaitable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hadir.api import main as app  # noqa: E402
from hadir.config import ClinicConfig  # noqa: E402
from hadir.evals.compare import (  # noqa: E402
    SeedDay,
    play_seed,
    play_until_reached,
    render,
)
from hadir.evals.day import scorer_in_use  # noqa: E402
from hadir.shared.clock import SystemClock  # noqa: E402

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "evals" / "results" / "value.md"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Baseline against Hadir, over seeded days.")
    parser.add_argument("--agent", choices=sorted(app.AGENT_NAMES), help="default: HADIR_AGENT")
    parser.add_argument("--model", help="use this model in place of LLM_MODEL_AGENT")
    parser.add_argument("--reasoning-effort", help="use this in place of LLM_REASONING_EFFORT")
    parser.add_argument("--guard-model", help="use this model in place of LLM_MODEL_GUARD")
    parser.add_argument("--no-judge", action="store_true", help="the guard's rules only")
    parser.add_argument("--seeds", type=int, default=20, help="how many seeded days")
    parser.add_argument("--first-seed", type=int, default=1, help="the first seed")
    parser.add_argument(
        "--tries",
        type=int,
        default=3,
        help="plays of a seed in which the model provider could not be reached",
    )
    parser.add_argument("--step-seconds", type=float, default=0.0, help="a patient's pause")
    parser.add_argument("--concurrency", type=int, default=4, help="conversations at one time")
    parser.add_argument("--price-in", type=float, help="USD for a million input tokens")
    parser.add_argument("--price-out", type=float, help="USD for a million output tokens")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where the page is written")
    return parser.parse_args()


async def compare(args: argparse.Namespace) -> int:
    given = {
        "HADIR_AGENT": args.agent,
        "LLM_MODEL_AGENT": args.model,
        "LLM_REASONING_EFFORT": args.reasoning_effort,
        "LLM_MODEL_GUARD": args.guard_model,
    }
    for name, value in given.items():
        if value:
            os.environ[name] = value
    if args.no_judge:
        os.environ.pop("LLM_MODEL_GUARD", None)

    agent, agent_name = app.make_agent()
    judge, guard_name = app.make_judge()
    scored_by = scorer_in_use(app.seeded_clinic()[0])
    print(
        f"Answered by: {agent_name}. Guard: {guard_name}. Risk scores: {scored_by}. "
        f"Seeds: {args.seeds}."
    )

    def cost() -> float | None:
        used = getattr(agent, "usage", None)
        if used is None or args.price_in is None or args.price_out is None:
            return None
        return (used.input_tokens * args.price_in + used.output_tokens * args.price_out) / 1e6

    days: list[SeedDay] = []
    played_again: list[str] = []
    for seed in range(args.first_seed, args.first_seed + args.seeds):

        def play(seed: int = seed) -> Awaitable[SeedDay]:
            return play_seed(
                agent,
                app.seeded_clinic,
                seed,
                judge=judge,
                concurrency=args.concurrency,
                step_seconds=args.step_seconds,
                cost=cost,
            )

        day, again = await play_until_reached(play, tries=args.tries)
        if day.unreached_turns:
            # A day the provider never answered would be counted as a day nobody was helped.
            print(
                f"Stopped at seed {seed}: the model provider could not be reached in "
                f"{again + 1} plays. No page was written. Run it again later."
            )
            return 2
        if again:
            played_again.append(f"{seed} ({again + 1} plays)")
            print(
                f"  seed {seed}: the model provider could not be reached. Played {again + 1} times."
            )
        days.append(day)
        value = day.value()
        print(
            f"  seed {seed}: {day.conversations} conversations, {value.rescued} rescued, "
            f"{value.refilled} of {value.freed} refilled, AED {value.protected_aed} protected, "
            f"{day.failed_turns} failed turns, {day.seconds:.0f} s",
            flush=True,
        )

    # A play dropped for a connection fault is not in any day's cost, and it was paid for.
    lost = (
        [
            "Seeds played again because the model provider could not be reached: "
            f"{', '.join(played_again)}. A connection fault is not an answer and says nothing "
            "about the agent, so the play it hit was dropped. Its model calls are not in the "
            "cost per day."
        ]
        if played_again
        else []
    )
    # Every seed reads the risk model's file again, so a file replaced half-way matters.
    at_the_end = scorer_in_use(app.seeded_clinic()[0])
    changed = (
        [f"The risk model's file changed during the run. At the end: {at_the_end}."]
        if at_the_end != scored_by
        else []
    )
    page = render(
        days,
        on=f"{SystemClock().now():%d %B %Y}".lstrip("0"),
        agent=agent_name,
        guard=guard_name,
        config=ClinicConfig(),
        scored_by=scored_by,
        notes=[*changed, *lost],
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8", newline="\n")
    print(f"Comparison written to {args.out}.")
    return 1 if any(day.broken for day in days) else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")
    sys.exit(asyncio.run(compare(arguments())))
