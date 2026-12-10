"""Play one simulated day in the terminal and print what happened.

Run from the backend folder:

    uv run python scripts/simulate_day.py --agent stub             the keyword stub
    uv run --env-file ../.env python scripts/simulate_day.py       the agent set in .env

The patients follow a script and the clinic is synthetic. The figures show
whether the loop works with this agent. They say nothing about real patients.
With the LLM agent every turn is at least one paid model call.

    --patients model       a model plays each persona, in its own words (LLM_MODEL_PERSONA)

A patient played by a model answers what the agent asked, and is different every
time. Each message it writes is one more paid model call.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import statistics
import sys
import time
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hadir.agents.guard.rules import Direction  # noqa: E402
from hadir.agents.ports import Agent, AgentTurn, BoundTools  # noqa: E402
from hadir.agents.runner import RunnerLimits  # noqa: E402
from hadir.api import main as app  # noqa: E402
from hadir.core import Core  # noqa: E402
from hadir.engagement.domain.transcript import Role  # noqa: E402
from hadir.evals.day import CUT_OFF, TALKING, Followed  # noqa: E402
from hadir.evals.day import EXPECTED as WITH_THE_STUB  # noqa: E402
from hadir.oversight.domain import EscalationCategory  # noqa: E402
from hadir.shared.events import Actor, EventType, events_of  # noqa: E402
from hadir.simulator.run_day import Simulator  # noqa: E402

RUN = "run-terminal"


@dataclass
class Attempt:
    """One call of the agent: how long it took, the tools it used and how it ended."""

    conversation_id: str
    calls: list[str] = field(default_factory=list)
    seconds: float = 0.0
    failed: str = ""


class Watched:
    """Records what the agent does and how it fails. The pipeline logs only the kind of failure."""

    def __init__(self, agent: Agent) -> None:
        self.agent = agent
        self.failures: Counter[str] = Counter()
        self.examples: dict[str, str] = {}
        self.attempts: list[Attempt] = []
        self.refused: Counter[str] = Counter()

    async def reply(self, turn: AgentTurn, tools: BoundTools) -> list[str]:
        attempt = Attempt(TALKING.get())
        self.attempts.append(attempt)

        def noted(name: str) -> Callable[..., dict[str, Any]]:
            def call(*args: Any, **given: Any) -> dict[str, Any]:
                result = tools[name](*args, **given)  # on the caller's thread, as the tool needs
                named = [f"{key}={value!r}" for key, value in given.items()]
                said = ", ".join([*(repr(value) for value in args), *named])
                outcome = "ok" if result.get("ok") else f"REFUSED: {result.get('code')}"
                if not result.get("ok"):
                    self.refused[f"{name} {result.get('code')}"] += 1
                attempt.calls.append(f"{name}({said})  [{outcome}]")
                return result

            return call

        started = time.perf_counter()
        try:
            return await self.agent.reply(turn, {name: noted(name) for name in tools})
        except BaseException as error:  # a cancelled turn is one the pipeline cut off
            kind = type(error).__name__
            self.failures[kind] += 1
            said = "the turn ran past the pipeline's time limit" if kind == CUT_OFF else str(error)
            self.examples.setdefault(kind, " ".join(said.split())[:200])
            attempt.failed = kind
            raise
        finally:
            attempt.seconds = time.perf_counter() - started


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One simulated day, reported in the terminal.")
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
    parser.add_argument(
        "--patients", choices=("scripted", "model"), help="who plays them. default: scripted"
    )
    parser.add_argument("--persona-model", help="use this model in place of LLM_MODEL_PERSONA")
    parser.add_argument(
        "--persona-reasoning-effort", help="use this in place of LLM_REASONING_EFFORT_PERSONA"
    )
    parser.add_argument("--step-seconds", type=float, default=0.0, help="a patient's pause")
    parser.add_argument("--concurrency", type=int, default=4, help="conversations at one time")
    parser.add_argument("--price-in", type=float, help="USD for a million input tokens")
    parser.add_argument("--price-out", type=float, help="USD for a million output tokens")
    parser.add_argument("--transcripts", type=Path, help="write every conversation to this file")
    return parser.parse_args()


async def play(args: argparse.Namespace) -> int:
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
    # Scripted unless asked for: a setting left in .env must not change what a run measures.
    os.environ["HADIR_SIMULATOR"] = args.patients or "scripted"
    if args.persona_model:
        os.environ["LLM_MODEL_PERSONA"] = args.persona_model
    if args.persona_reasoning_effort:
        os.environ["LLM_REASONING_EFFORT_PERSONA"] = args.persona_reasoning_effort
    core, data, clinic_date = app.seeded_clinic()
    agent, agent_name = app.make_agent()
    judge, guard_name = app.make_judge()
    patients, patients_name, patients_usage = app.make_patients()
    assert patients is not None
    watched = Watched(agent)
    simulator = Simulator(
        core,
        Followed(core, watched, judge=judge),
        birthdays={patient.id: patient.date_of_birth for patient in data.patients},
        step_seconds=args.step_seconds,
        concurrency=args.concurrency,
        patients=patients,
    )
    plan = core.prepare_run(clinic_date, RUN)
    print(f"Clinic day {clinic_date:%A %d %B}. Answered by: {agent_name}.")
    print(f"Guard: {guard_name}.")
    if guard_name != app.GUARD_RULES_ONLY:
        effort = os.environ.get("LLM_REASONING_EFFORT_GUARD", "").strip()
        print(f"The judge's reasoning effort: {effort or 'not set, so its model default'}.")
    if os.environ.get("HADIR_AGENT", "").strip().lower() == "llm":
        effort = os.environ.get("LLM_REASONING_EFFORT", "").strip()
        print(f"Reasoning effort: {effort or 'not set, so the model uses its default'}.")
    print(f"Patients: {patients_name}. Contacting {len(plan.to_contact)}.")
    if patients_usage is not None:
        effort = os.environ.get("LLM_REASONING_EFFORT_PERSONA", "").strip()
        print(f"The patients' reasoning effort: {effort or 'not set, so its model default'}.")
    print()

    started = time.perf_counter()
    broken = ""
    try:
        await simulator.run(plan, RUN)
    except RuntimeError as error:
        broken = str(error)
    seconds = time.perf_counter() - started
    simulator.close()

    differences = conversations(core, simulator)
    summary(core)
    handed_over = failures(core, simulator, watched)
    usage(agent, seconds, args)
    judge_usage(judge, args)
    patients_use(patients_usage, args)
    if args.transcripts:
        write_transcripts(args.transcripts, core, simulator, watched)
        print(f"Conversations written to {args.transcripts}.")
    if broken:
        print(f"\nThe run did not finish cleanly: {broken}.")
    return 1 if broken or handed_over or differences else 0


def conversations(core: Core, simulator: Simulator) -> int:
    print(f"{'patient':<20}{'ends':<34}compared with the scripted day and the stub")
    differences = 0
    for conversation in core.conversations.all():
        persona = simulator.personas.get(conversation.id, "?")
        outcome = conversation.outcome.value if conversation.outcome else "-"
        ends = f"{conversation.status.value} {outcome}"
        expected = WITH_THE_STUB.get(persona, "?")
        same = ends == expected
        differences += not same
        print(f"{persona:<20}{ends:<34}{'same' if same else f'DIFFERENT: stub {expected}'}")
    return differences


def summary(core: Core) -> None:
    ledger = core.ledger(RUN)
    print(
        f"\nLedger: {ledger.resolved} of {ledger.at_risk} at risk resolved "
        f"({ledger.confirmed} confirmed, {ledger.rescheduled} rescheduled, "
        f"{ledger.converted_to_video} to video). "
        f"Slots freed {ledger.slots_freed}, refilled {ledger.slots_refilled}."
    )
    print(
        f"Conversations closed with a result: {ledger.conversations_completed}. "
        f"Minutes saved: {ledger.minutes_saved} (an assumed {core.config.minutes_per_manual_call} "
        "minutes a call)."
    )
    raised = Counter(escalation.category.value for escalation in core.escalations.open())
    listed = ", ".join(f"{count} {category}" for category, count in sorted(raised.items()))
    print(f"Open escalations: {ledger.open_escalations} ({listed or 'none'}).")
    shown = len(events_of(core.log, EventType.POLICY_WARNING_SHOWN))
    accepted = len(events_of(core.log, EventType.POLICY_WARNING_ACKNOWLEDGED))
    print(f"Warning cards: {shown} shown, {accepted} accepted.")


def failures(core: Core, simulator: Simulator, watched: Watched) -> int:
    """What went wrong on the agent's side, by patient."""
    handed_over = [
        simulator.personas.get(event.conversation_id or "", "?")
        for event in events_of(core.log, EventType.ESCALATION_RAISED)
        if event.actor is Actor.SYSTEM
        and event.payload["category"] == EscalationCategory.AGENT_UNCERTAIN.value
    ]
    blocked = Counter(
        f"{simulator.personas.get(event.conversation_id or '', '?')} ({event.payload['rule']})"
        for event in events_of(core.log, EventType.GUARD_TRIGGERED)
        if event.payload["blocked"] and event.payload["direction"] == Direction.OUTBOUND.value
    )
    print(f"\nTurns the agent failed: {sum(watched.failures.values())}.")
    for kind, count in watched.failures.most_common():
        print(f"  {count} x {kind}: {watched.examples[kind]}")
    print(f"Handed to a person because the agent failed: {', '.join(handed_over) or 'none'}.")
    print(f"Agent messages the guard blocked: {', '.join(sorted(blocked)) or 'none'}.")
    judged = Counter(
        f"{simulator.personas.get(event.conversation_id or '', '?')} ({event.payload['rule']})"
        for event in events_of(core.log, EventType.GUARD_TRIGGERED)
        if event.payload["rule"].startswith("judge-")
    )
    listed = ", ".join(f"{count} x {what}" for what, count in sorted(judged.items()))
    print(f"What the guard's judge said, where it said something: {listed or 'nothing'}.")
    refused = ", ".join(f"{count} x {what}" for what, count in watched.refused.most_common())
    print(f"Tool calls the core refused: {refused or 'none'}.")
    if core.config.languages == ("en",):
        strays = Counter(
            simulator.personas.get(conversation.id, "?")
            for conversation in core.conversations.all()
            for message in core.transcript.all(conversation.id)
            if message.role is Role.AGENT and another_script(message.text)
        )
        listed = ", ".join(f"{count} x {persona}" for persona, count in sorted(strays.items()))
        print(f"Agent messages with a word that is not in Latin letters: {listed or 'none'}.")
    took = [attempt.seconds for attempt in watched.attempts]
    if took:
        print(
            f"Agent turns: {len(took)}, median {statistics.median(took):.1f} s, "
            f"slowest {max(took):.1f} s. The pipeline cuts a turn at "
            f"{RunnerLimits().reply_timeout_seconds:.0f} s."
        )
    return len(handed_over)


def another_script(text: str) -> bool:
    """A letter that is not Latin. A rough sign that a message is not in English: it
    misses a language written in Latin letters."""
    return any(
        character.isalpha() and "LATIN" not in unicodedata.name(character, "") for character in text
    )


def write_transcripts(path: Path, core: Core, simulator: Simulator, watched: Watched) -> None:
    """Every conversation of the run: what was said, then what the agent did turn by turn.
    The patients are synthetic, and the file is for reading a run, not for keeping."""
    lines: list[str] = []
    for conversation in core.conversations.all():
        persona = simulator.personas.get(conversation.id, "?")
        outcome = conversation.outcome.value if conversation.outcome else "-"
        lines.append(f"== {persona}: {conversation.status.value} {outcome}")
        lines.extend(
            f"  {message.role.value}: {message.text}"
            for message in core.transcript.all(conversation.id)
        )
        lines.append("  -- the agent's turns")
        for attempt in watched.attempts:
            if attempt.conversation_id == conversation.id:
                failed = f", FAILED: {attempt.failed}" if attempt.failed else ""
                lines.append(f"  turn, {attempt.seconds:.1f} s{failed}")
                lines.extend(f"    {call}" for call in attempt.calls)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def usage(agent: Agent, seconds: float, args: argparse.Namespace) -> None:
    print(f"\nRun time: {seconds:.1f} s at {args.concurrency} conversations at a time.")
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


def judge_usage(judge: object, args: argparse.Namespace) -> None:
    """What the guard's judge used. Its model may differ from the agent's, so a cost is
    printed only when the two are the same model and the prices given apply to both."""
    used = getattr(judge, "usage", None)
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


def patients_use(used: object, args: argparse.Namespace) -> None:
    """What the model that plays the patients used. A cost is printed only when it is
    the agent's model, so that the prices given apply to it."""
    if used is None:
        return
    print(
        f"Patients' model: {used.calls} calls, {used.failed} with no answer, "
        f"{used.input_tokens:,} input tokens, {used.output_tokens:,} output tokens."
    )
    same_model = os.environ.get("LLM_MODEL_PERSONA") == os.environ.get("LLM_MODEL_AGENT")
    if same_model and args.price_in is not None and args.price_out is not None:
        cost = (used.input_tokens * args.price_in + used.output_tokens * args.price_out) / 1e6
        print(f"Patients' cost at the prices given: USD {cost:.4f}.")


if __name__ == "__main__":
    # An error text may hold a letter the terminal's code page lacks. Print it as an escape.
    sys.stdout.reconfigure(errors="backslashreplace")
    sys.exit(asyncio.run(play(arguments())))
