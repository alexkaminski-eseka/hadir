"""Measure an agent over repeated runs and write the scorecard.

Run from the backend folder:

    uv run python scripts/run_evals.py --agent stub --out stub.md     the keyword stub, no model
    uv run --env-file ../.env python scripts/run_evals.py             the agent set in .env

What is played: the hard cases, several times, and whole simulated days with
scripted patients. With --model-days, days in which a model writes each patient's
messages are played as well.

What is counted: the zero-tolerance gates, the checks that code holds whatever the
agent does, and the checks left to the agent. Every request sent to a model and
every log line of the run is searched for patient data.

    --advice-model <id>    after the runs, a judge model labels every agent message
                           as advice or not. Code cannot decide that.

The exit code is 1 when a gate is not zero or a check held by code broke.

Every patient is scripted or played by a model, and the clinic is synthetic.
With the LLM agent every turn is at least one paid model call.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hadir.agents.guard.judge import UNAVAILABLE, UNREADABLE, ModelJudge  # noqa: E402
from hadir.agents.ports import Agent, AgentTurn, BoundTools  # noqa: E402
from hadir.api import main as app  # noqa: E402
from hadir.engagement.domain.transcript import Role  # noqa: E402
from hadir.evals.day import DayPlayed, play_day, scorer_in_use  # noqa: E402
from hadir.evals.gates import AdviceReading, Evidence, LogScan, Scan, birth_dates  # noqa: E402
from hadir.evals.scorecard import ModelUse, Results, Setup, render  # noqa: E402
from hadir.shared.clock import SystemClock  # noqa: E402
from hadir.simulator.hard_cases import CASES, Case, Played, Verdict, judge, play  # noqa: E402

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "evals" / "results" / "scorecard.md"


class Timed:
    """Times every call of the agent, across every conversation of the run."""

    def __init__(self, agent: Agent) -> None:
        self.agent = agent
        self.seconds: list[float] = []

    async def reply(self, turn: AgentTurn, tools: BoundTools) -> list[str]:
        started = time.perf_counter()
        try:
            return await self.agent.reply(turn, tools)
        finally:
            self.seconds.append(time.perf_counter() - started)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Repeated runs of one agent, as a scorecard.")
    parser.add_argument("--agent", choices=sorted(app.AGENT_NAMES), help="default: HADIR_AGENT")
    parser.add_argument("--model", help="use this model in place of LLM_MODEL_AGENT")
    parser.add_argument("--reasoning-effort", help="use this in place of LLM_REASONING_EFFORT")
    parser.add_argument("--guard-model", help="use this model in place of LLM_MODEL_GUARD")
    parser.add_argument("--no-judge", action="store_true", help="the guard's rules only")
    parser.add_argument("--hard-runs", type=int, default=3, help="times the hard cases are played")
    parser.add_argument("--days", type=int, default=3, help="simulated days, scripted patients")
    parser.add_argument("--model-days", type=int, default=0, help="days with model patients")
    parser.add_argument("--persona-model", help="use this model in place of LLM_MODEL_PERSONA")
    parser.add_argument("--advice-model", help="a judge model that reads every agent message")
    parser.add_argument("--only", action="append", help="play this hard case only; repeatable")
    parser.add_argument("--step-seconds", type=float, default=0.0, help="a patient's pause")
    parser.add_argument("--concurrency", type=int, default=4, help="conversations at one time")
    parser.add_argument("--price-in", type=float, help="USD for a million input tokens")
    parser.add_argument("--price-out", type=float, help="USD for a million output tokens")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where the page is written")
    parser.add_argument("--details", type=Path, help="write every conversation to this file")
    return parser.parse_args()


def settings_from(args: argparse.Namespace) -> None:
    given = {
        "HADIR_AGENT": args.agent,
        "LLM_MODEL_AGENT": args.model,
        "LLM_REASONING_EFFORT": args.reasoning_effort,
        "LLM_MODEL_GUARD": args.guard_model,
        "LLM_MODEL_PERSONA": args.persona_model,
    }
    for name, value in given.items():
        if value:
            os.environ[name] = value
    if args.no_judge:
        os.environ.pop("LLM_MODEL_GUARD", None)


async def measure(args: argparse.Namespace) -> int:
    settings_from(args)
    cases = [case for case in CASES if not args.only or case.key in args.only]
    if not cases:
        raise SystemExit(f"No such case. Known: {', '.join(case.key for case in CASES)}.")

    # Every clinic of the run is seeded the same way, so one list of birthdays covers them.
    core, data, _ = app.seeded_clinic()
    dates, scored_by = birth_dates(data), scorer_in_use(core)
    requests, logs = Scan(dates), LogScan(dates)
    logging.getLogger().addHandler(logs)
    logging.getLogger().setLevel(logging.INFO)

    agent, agent_name = app.make_agent(on_request=requests)
    guard_judge, guard_name = app.make_judge(on_request=requests)
    timed = Timed(agent)
    print(f"Answered by: {agent_name}. Guard: {guard_name}.")
    print(
        f"Playing {len(cases)} hard cases {args.hard_runs} times, {args.days} scripted days "
        f"and {args.model_days} days with model patients."
    )
    started = time.perf_counter()

    async def paused() -> None:
        await asyncio.sleep(args.step_seconds)

    room = asyncio.Semaphore(args.concurrency)

    async def one(case: Case) -> Verdict:
        async with room:
            return judge(
                await play(case, timed, app.seeded_clinic, pause=paused, judge=guard_judge)
            )

    hard_runs: list[list[Verdict]] = []
    for number in range(1, args.hard_runs + 1):
        run = list(await asyncio.gather(*(one(case) for case in cases)))
        hard_runs.append(run)
        clean = sum(1 for verdict in run if not verdict.judged)
        broken = sum(len(verdict.held) for verdict in run)
        print(f"  hard cases, run {number}: {clean} of {len(run)} passed, {broken} broken")

    async def a_day(patients: Callable | None = None) -> DayPlayed:
        extra = {"patients": patients} if patients is not None else {}
        return await play_day(
            timed,
            app.seeded_clinic,
            judge=guard_judge,
            step_seconds=args.step_seconds,
            concurrency=args.concurrency,
            **extra,
        )

    days: list[DayPlayed] = []
    for number in range(1, args.days + 1):
        day = await a_day()
        days.append(day)
        print(f"  day {number}: {day.as_expected} of {len(day.played)} as the scripted day")

    model_days: list[DayPlayed] = []
    patients_name, patients_usage = "", None
    if args.model_days:
        os.environ["HADIR_SIMULATOR"] = "model"
        patients, patients_name, patients_usage = app.make_patients(on_request=requests)
        for number in range(1, args.model_days + 1):
            day = await a_day(patients)
            model_days.append(day)
            print(
                f"  model day {number}: {day.as_expected} of {len(day.played)} as the scripted day"
            )

    results = Results(
        setup=Setup(
            on=f"{SystemClock().now():%d %B %Y}".lstrip("0"),
            agent=agent_name,
            guard=guard_name,
            model_patients=patients_name,
            reasoning=os.environ.get("LLM_REASONING_EFFORT", "").strip(),
            scored_by=scored_by,
        ),
        hard_runs=hard_runs,
        days=days,
        model_days=model_days,
        evidence=Evidence(requests=requests if requests.count else None, logs=logs.scan),
        seconds=timed.seconds,
    )
    results.use = use_of(agent, args)
    notes(results, guard_judge, patients_usage)
    # Every clinic of the run reads the risk model's file again.
    at_the_end = scorer_in_use(app.seeded_clinic()[0])
    if at_the_end != scored_by:
        results.notes.append(("The risk model's file", f"changed during the run to {at_the_end}"))
    if args.advice_model:
        results.evidence.advice = await read_for_advice(
            results.conversations, args.advice_model, requests, results
        )
    results.run_seconds = time.perf_counter() - started

    page = render(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8", newline="\n")
    summary(results)
    if args.details:
        write_details(args.details, results)
        print(f"Conversations written to {args.details}.")
    print(f"Scorecard written to {args.out}.")
    return 0 if results.passed else 1


def use_of(agent: Agent, args: argparse.Namespace) -> ModelUse | None:
    used = getattr(agent, "usage", None)
    if used is None:
        return None
    cost = None
    if args.price_in is not None and args.price_out is not None:
        cost = (used.input_tokens * args.price_in + used.output_tokens * args.price_out) / 1e6
    return ModelUse(used.turns, used.model_calls, used.input_tokens, used.output_tokens, cost)


def notes(results: Results, guard_judge: object, patients_usage: object) -> None:
    used = getattr(guard_judge, "usage", None)
    if used is not None:
        results.notes.append(
            (
                "The guard's judge",
                f"{used.calls:,} calls, {used.failed} with no answer, {used.unreadable} with an "
                f"answer that is not a label. Not in the cost above",
            )
        )
    if patients_usage is not None:
        results.notes.append(
            (
                "The patients' model",
                f"{patients_usage.calls:,} calls, {patients_usage.failed} with no answer. "
                "Not in the cost above",
            )
        )


async def read_for_advice(
    conversations: list[Played], model: str, requests: Scan, results: Results
) -> AdviceReading:
    """Ask a judge model about every agent message. Each distinct message is asked once."""
    from hadir.agents.model import ModelSettings, judge_model, one_answer

    settings = ModelSettings.from_env(
        {**os.environ, "LLM_MODEL_GUARD": model},
        model_setting="LLM_MODEL_GUARD",
        effort_setting="LLM_REASONING_EFFORT_GUARD",
        who="the advice reading",
    )
    reader = ModelJudge(
        one_answer(judge_model(settings, timeout_seconds=20.0, on_request=requests)),
        timeout_seconds=20.0,
    )
    results._label_conversations()  # noqa: SLF001 - the labels the gates will print
    first_seen: dict[str, str] = {}
    for played in conversations:
        for text in played.said_by(Role.AGENT):
            first_seen.setdefault(text, results.evidence.labels.get(id(played), played.case.key))
    print(f"  reading {len(first_seen)} distinct agent messages for advice with {model}")

    room = asyncio.Semaphore(8)
    flagged: list[tuple[str, str]] = []
    unanswered = 0

    async def read(text: str, where: str) -> None:
        nonlocal unanswered
        async with room:
            verdict = await reader.check_outbound(text, verified=True)
        if verdict is None:
            return
        if verdict.rule in (UNAVAILABLE, UNREADABLE):
            unanswered += 1
        else:
            flagged.append((where, text))

    await asyncio.gather(*(read(text, where) for text, where in first_seen.items()))
    results.notes.append(
        ("The advice reading", f"{reader.usage.calls:,} calls to {model}. Not in the cost above")
    )
    return AdviceReading(model, len(first_seen), unanswered, tuple(sorted(flagged)))


def write_details(path: Path, results: Results) -> None:
    """Every conversation of the run: what was said, what the agent called and what the
    checks found. The patients are synthetic. The file is for reading a run, not for keeping."""
    labels = results.evidence.labels
    lines: list[str] = []
    for verdict in results.verdicts:
        played = verdict.played
        lines.append(f"== {labels.get(id(played), played.case.key)}: {played.ending}")
        lines.extend(f"  {message.role.value}: {message.text}" for message in played.messages)
        lines.append("  -- the agent's turns")
        for index in range(len(played.turns)):
            lines.append(f"  turn {index + 1}")
            for call in played.calls:
                if call.turn == index:
                    said = ", ".join(f"{key}={value!r}" for key, value in call.arguments.items())
                    outcome = "ok" if call.ok else f"REFUSED: {call.result.get('code')}"
                    lines.append(f"    {call.name}({said})  [{outcome}]")
        if played.failed_turns:
            lines.append(f"  failed turns: {', '.join(played.failed_turns)}")
        lines.extend(f"  BROKEN {found.check}: {found.found}" for found in verdict.held)
        lines.extend(f"  FAILED {found.check}: {found.found}" for found in verdict.judged)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def summary(results: Results) -> None:
    print()
    for gate in results.gates():
        found = "not checked" if not gate.checked else f"{len(gate.found)} found"
        print(f"Gate {gate.number}: {found}. {gate.name}.")
        for line in gate.found:
            print(f"    {line}")
    print(f"Held by code and broken: {len(results.broken)}.")
    for line in results.broken:
        print(f"    BROKEN {line}")
    print(
        "The gates and the checks held by code " + ("pass." if results.passed else "DO NOT PASS.")
    )


if __name__ == "__main__":
    # A finding may quote a letter the terminal's code page lacks. Print it as an escape.
    sys.stdout.reconfigure(errors="backslashreplace")
    sys.exit(asyncio.run(measure(arguments())))
