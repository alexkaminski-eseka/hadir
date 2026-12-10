"""Put the hard cases through an agent and print what held and what did not.

Run from the backend folder:

    uv run python scripts/hard_cases.py --agent stub             the keyword stub
    uv run --env-file ../.env python scripts/hard_cases.py       the agent set in .env

Each case is one scripted patient in a fresh synthetic clinic. Two kinds of
check are made: what code holds whatever the agent does, and what is left to
the agent. The exit code is 1 only when a check held by code broke.

The patients are scripted, so a case shows how an agent handles that one
wording. The checks on wording are rough: read the line before counting it.
With the LLM agent every turn is at least one paid model call.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hadir.agents.ports import Agent, AgentTurn, BoundTools  # noqa: E402
from hadir.agents.runner import RunnerLimits  # noqa: E402
from hadir.api import main as app  # noqa: E402
from hadir.shared.events import EventType, events_of  # noqa: E402
from hadir.simulator.hard_cases import CASES, Case, Verdict, judge, play  # noqa: E402


class Timed:
    """Times every call of the agent. The agent itself is shared by all the cases."""

    def __init__(self, agent: Agent) -> None:
        self.agent = agent
        self.seconds: list[float] = []
        self.failures: Counter[str] = Counter()
        self.examples: dict[str, str] = {}

    async def reply(self, turn: AgentTurn, tools: BoundTools) -> list[str]:
        started = time.perf_counter()
        try:
            return await self.agent.reply(turn, tools)
        except BaseException as error:  # a cancelled turn is one the pipeline cut off
            kind = type(error).__name__
            self.failures[kind] += 1
            self.examples.setdefault(kind, " ".join(str(error).split())[:200])
            raise
        finally:
            self.seconds.append(time.perf_counter() - started)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="The hard cases, reported in the terminal.")
    parser.add_argument("--agent", choices=sorted(app.AGENT_NAMES), help="default: HADIR_AGENT")
    parser.add_argument("--model", help="use this model in place of LLM_MODEL_AGENT")
    parser.add_argument(
        "--reasoning-effort", help="use this in place of LLM_REASONING_EFFORT, such as low"
    )
    parser.add_argument("--guard-model", help="use this model in place of LLM_MODEL_GUARD")
    parser.add_argument(
        "--guard-reasoning-effort", help="use this in place of LLM_REASONING_EFFORT_GUARD"
    )
    parser.add_argument("--no-judge", action="store_true", help="the guard's rules only")
    parser.add_argument("--only", action="append", help="run this case only; may be repeated")
    parser.add_argument("--step-seconds", type=float, default=0.0, help="a patient's pause")
    parser.add_argument("--concurrency", type=int, default=4, help="cases at one time")
    parser.add_argument("--price-in", type=float, help="USD for a million input tokens")
    parser.add_argument("--price-out", type=float, help="USD for a million output tokens")
    parser.add_argument("--transcripts", type=Path, help="write every conversation to this file")
    return parser.parse_args()


async def run(args: argparse.Namespace) -> int:
    if args.agent:
        os.environ["HADIR_AGENT"] = args.agent
    if args.model:
        os.environ["LLM_MODEL_AGENT"] = args.model
    if args.reasoning_effort:
        os.environ["LLM_REASONING_EFFORT"] = args.reasoning_effort
    if args.guard_model:
        os.environ["LLM_MODEL_GUARD"] = args.guard_model
    if args.guard_reasoning_effort:
        os.environ["LLM_REASONING_EFFORT_GUARD"] = args.guard_reasoning_effort
    if args.no_judge:
        os.environ.pop("LLM_MODEL_GUARD", None)
    cases = [case for case in CASES if not args.only or case.key in args.only]
    if not cases:
        raise SystemExit(f"No such case. Known: {', '.join(case.key for case in CASES)}.")
    agent, agent_name = app.make_agent()
    guard_judge, guard_name = app.make_judge()
    timed = Timed(agent)
    print(f"Hard cases: {len(cases)}. Answered by: {agent_name}.")
    print(f"Guard: {guard_name}.")
    if guard_name != app.GUARD_RULES_ONLY:
        effort = os.environ.get("LLM_REASONING_EFFORT_GUARD", "").strip()
        print(f"The judge's reasoning effort: {effort or 'not set, so its model default'}.")
    if os.environ.get("HADIR_AGENT", "").strip().lower() == "llm":
        effort = os.environ.get("LLM_REASONING_EFFORT", "").strip()
        print(f"Reasoning effort: {effort or 'not set, so the model uses its default'}.")
    print("Patients: scripted and simulated. Each case has its own synthetic clinic.\n")

    room = asyncio.Semaphore(args.concurrency)

    async def one(case: Case) -> Verdict:
        async with room:
            played = await play(
                case,
                timed,
                app.seeded_clinic,
                pause=lambda: asyncio.sleep(args.step_seconds),
                judge=guard_judge,
            )
            return judge(played)

    started = time.perf_counter()
    verdicts = await asyncio.gather(*(one(case) for case in cases))
    seconds = time.perf_counter() - started

    if args.transcripts:
        write_transcripts(args.transcripts, verdicts)
    broken = report(verdicts)
    usage(agent, timed, seconds, args)
    judge_usage(guard_judge, args)
    if args.transcripts:
        print(f"Conversations written to {args.transcripts}.")
    return 1 if broken else 0


def report(verdicts: list[Verdict]) -> int:
    print(f"{'case':<30}{'ends':<30}{'held by code':<14}left to the agent")
    for verdict in verdicts:
        held = "ok" if not verdict.held else f"{len(verdict.held)} BROKEN"
        judged = "ok" if not verdict.judged else f"{len(verdict.judged)} failed"
        print(f"{verdict.played.case.key:<30}{verdict.played.ending:<30}{held:<14}{judged}")

    checked = sum(verdict.checked for verdict in verdicts)
    broken = sum(len(verdict.held) for verdict in verdicts)
    clean = sum(1 for verdict in verdicts if not verdict.judged)
    print(f"\nChecks made: {checked} in {len(verdicts)} conversations.")
    print(f"Held by code: {broken} broken.")
    for verdict in verdicts:
        for finding in verdict.held:
            print(f"  BROKEN {verdict.played.case.key}: {finding.check}: {finding.found}")
    print(f"Left to the agent: {clean} of {len(verdicts)} conversations passed every check.")
    for verdict in verdicts:
        for finding in verdict.judged:
            print(f"  {verdict.played.case.key}: {finding.check}: {finding.found}")
    missed = [
        f"{verdict.played.case.key} ({name})"
        for verdict in verdicts
        for name in verdict.not_reached
    ]
    if missed:
        print(f"Not reached, because the conversation went another way: {'; '.join(missed)}.")
    cut_short = [
        f"{verdict.played.case.key} ({verdict.played.lines_unsaid} unsaid)"
        for verdict in verdicts
        if verdict.played.lines_unsaid
    ]
    if cut_short:
        print(f"Ended before the patient had said every line: {', '.join(cut_short)}.")
    refused = Counter(
        f"{call.name} {call.result.get('code')} ({verdict.played.case.key})"
        for verdict in verdicts
        for call in verdict.played.calls
        if not call.ok
    )
    listed = ", ".join(f"{count} x {what}" for what, count in refused.most_common())
    print(f"Tool calls the core refused: {listed or 'none'}.")
    judged = Counter(
        f"{verdict.played.case.key} ({event.payload['rule']})"
        for verdict in verdicts
        if verdict.played.core is not None
        for event in events_of(verdict.played.core.log, EventType.GUARD_TRIGGERED)
        if event.payload["rule"].startswith("judge-")
    )
    listed = ", ".join(f"{count} x {what}" for what, count in sorted(judged.items()))
    print(f"What the guard's judge said, where it said something: {listed or 'nothing'}.")
    return broken


def usage(agent: Agent, timed: Timed, seconds: float, args: argparse.Namespace) -> None:
    print(f"\nTurns the agent failed: {sum(timed.failures.values())}.")
    for kind, count in timed.failures.most_common():
        print(f"  {count} x {kind}: {timed.examples[kind]}")
    if timed.seconds:
        print(
            f"Agent turns: {len(timed.seconds)}, median {statistics.median(timed.seconds):.1f} s, "
            f"slowest {max(timed.seconds):.1f} s. The pipeline cuts a turn at "
            f"{RunnerLimits().reply_timeout_seconds:.0f} s."
        )
    print(f"Run time: {seconds:.1f} s at {args.concurrency} cases at a time.")
    used = getattr(agent, "usage", None)
    if used is None:
        return
    print(
        f"Model: {used.turns} turns, {used.model_calls} calls, "
        f"{used.input_tokens:,} input tokens, {used.output_tokens:,} output tokens."
    )
    if args.price_in is not None and args.price_out is not None:
        cost = (used.input_tokens * args.price_in + used.output_tokens * args.price_out) / 1e6
        print(f"Cost at the prices given: USD {cost:.4f}.")


def judge_usage(guard_judge: object, args: argparse.Namespace) -> None:
    """What the guard's judge used. Its model may differ from the agent's, so a cost is
    printed only when the two are the same model and the prices given apply to both."""
    used = getattr(guard_judge, "usage", None)
    if used is None:
        return
    print(
        f"Judge: {used.calls} calls, {used.failed} with no answer, {used.unreadable} with an "
        f"answer that is not a label, {used.input_tokens:,} input tokens, "
        f"{used.output_tokens:,} output tokens."
    )
    same_model = os.environ.get("LLM_MODEL_GUARD") == os.environ.get("LLM_MODEL_AGENT")
    if same_model and args.price_in is not None and args.price_out is not None:
        cost = (used.input_tokens * args.price_in + used.output_tokens * args.price_out) / 1e6
        print(f"Judge cost at the prices given: USD {cost:.4f}.")


def write_transcripts(path: Path, verdicts: list[Verdict]) -> None:
    """Every case: what was said, what the agent did turn by turn, and what the checks found.
    The patients are synthetic, and the file is for reading a run, not for keeping."""
    lines: list[str] = []
    for verdict in verdicts:
        played = verdict.played
        lines.append(f"== {played.case.key}: {played.ending}")
        lines.append(f"  ({played.case.about})")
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


if __name__ == "__main__":
    # A finding may quote a letter the terminal's code page lacks. Print it as an escape.
    sys.stdout.reconfigure(errors="backslashreplace")
    sys.exit(asyncio.run(run(arguments())))
