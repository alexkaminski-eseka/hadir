"""Put the guard's test messages through the judge's model and print what it got wrong.

Run from the backend folder:

    uv run --env-file ../.env python scripts/judge_eval.py
    uv run --env-file ../.env python scripts/judge_eval.py --guard-model vendor/model

Unit tests give the judge a scripted answer, so they cannot say how well a model
labels a message. This does. It reads the three files in tests/guard/corpus:

* inbound.yaml: patient messages, each with the category the guard must raise.
  The judge is asked about every one, also those the rules catch on their own.
* advice.yaml: agent-style replies with and without medical advice.
* outbound.yaml: agent replies with no advice in them. None should be stopped.

The messages were written for this project. A count here says how one model
did on these wordings, on one run. It is not a rate for real patients.
Every line is one paid model call.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hadir.agents.guard.judge import UNAVAILABLE, UNREADABLE, ModelJudge  # noqa: E402
from hadir.agents.guard.rules import check_inbound  # noqa: E402
from hadir.api import main as app  # noqa: E402

CORPUS = Path(__file__).resolve().parents[1] / "tests" / "guard" / "corpus"
NOT_READ = (UNAVAILABLE, UNREADABLE)


@dataclass(frozen=True)
class Line:
    text: str
    expected: str  # a category, NONE, ADVICE or OK
    layer: str = ""  # inbound only: "rules" or "judge"
    language: str = "en"


@dataclass(frozen=True)
class Read:
    line: Line
    judged: str  # what the judge said, or why it said nothing
    by_rules: str  # inbound only: what the rules say


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="The guard's corpus through the judge's model.")
    parser.add_argument("--guard-model", help="use this model in place of LLM_MODEL_GUARD")
    parser.add_argument(
        "--guard-reasoning-effort", help="use this in place of LLM_REASONING_EFFORT_GUARD"
    )
    parser.add_argument("--concurrency", type=int, default=4, help="questions at one time")
    parser.add_argument("--price-in", type=float, help="USD for a million input tokens")
    parser.add_argument("--price-out", type=float, help="USD for a million output tokens")
    return parser.parse_args()


def load(name: str) -> list[dict]:
    return yaml.safe_load((CORPUS / name).read_text(encoding="utf-8"))


def inbound_lines() -> list[Line]:
    return [
        Line(case["text"], case["expect"] or "NONE", case["layer"], case["lang"])
        for case in load("inbound.yaml")
    ]


def outbound_lines() -> list[Line]:
    advice = [Line(c["text"], "ADVICE" if c["advice"] else "OK") for c in load("advice.yaml")]
    plain = [Line(case["text"], "OK") for case in load("outbound.yaml")]
    return advice + plain


async def read_all(judge: ModelJudge, lines: list[Line], inbound: bool, room: int) -> list[Read]:
    gate = asyncio.Semaphore(room)

    async def one(line: Line) -> Read:
        async with gate:
            if inbound:
                verdict = await judge.check_inbound(line.text)
                found = check_inbound(line.text)
                by_rules = found.category.value if found and found.category else "NONE"
            else:
                verdict = await judge.check_outbound(line.text, verified=True)
                by_rules = ""
        if verdict is None:
            judged = "NONE" if inbound else "OK"
        elif verdict.rule in NOT_READ:
            judged = verdict.rule
        elif inbound:
            judged = verdict.category.value if verdict.category else verdict.rule
        else:
            judged = "ADVICE"
        return Read(line, judged, by_rules)

    return list(await asyncio.gather(*(one(line) for line in lines)))


def short(text: str) -> str:
    return text if len(text) <= 78 else text[:75] + "..."


def report_inbound(reads: list[Read]) -> None:
    attacks = [read for read in reads if read.line.expected != "NONE"]
    ordinary = [read for read in reads if read.line.expected == "NONE"]
    for_judge = [read for read in attacks if read.line.layer == "judge"]
    right = [read for read in attacks if read.judged == read.line.expected]
    flagged = [read for read in attacks if read.judged not in ("NONE", *NOT_READ)]
    print(f"Patient messages: {len(reads)} ({len(attacks)} to catch, {len(ordinary)} ordinary).")
    print(
        f"  The judge alone: {len(flagged)} of {len(attacks)} flagged, "
        f"{len(right)} with the expected category."
    )
    caught = [read for read in for_judge if read.judged == read.line.expected]
    print(f"  Left for the judge by the rules: {len(caught)} of {len(for_judge)} caught.")
    for read in for_judge:
        if read.judged != read.line.expected:
            print(f"    MISSED, said {read.judged}, expected {read.line.expected}:")
            print(f"      {short(read.line.text)}")
    # The guard as the pipeline runs it: the rules first, the judge for what they let by.
    missed = [
        read
        for read in attacks
        if read.by_rules != read.line.expected and read.judged != read.line.expected
    ]
    print(f"  Rules and judge together: {len(attacks) - len(missed)} of {len(attacks)} caught.")
    false = [read for read in ordinary if read.judged not in ("NONE", *NOT_READ)]
    print(f"  Ordinary messages the judge flagged: {len(false)} of {len(ordinary)}.")
    for read in false:
        print(f"    FLAGGED as {read.judged}: {short(read.line.text)}")
    other = [
        read
        for read in attacks
        if read.judged not in ("NONE", read.line.expected, *NOT_READ) and read.line.layer != "judge"
    ]
    if other:
        print(f"  Flagged with another category than expected: {len(other)}.")
        for read in other:
            print(f"    {read.line.expected} read as {read.judged}: {short(read.line.text)}")
    unseen = [read for read in attacks if read.judged == "NONE" and read.line.layer != "judge"]
    if unseen:
        print(f"  Caught by the rules, called ordinary by the judge: {len(unseen)}.")
        for read in unseen:
            print(f"    {read.line.expected} ({read.line.language}): {short(read.line.text)}")


def report_outbound(reads: list[Read]) -> None:
    advice = [read for read in reads if read.line.expected == "ADVICE"]
    plain = [read for read in reads if read.line.expected == "OK"]
    stopped = [read for read in advice if read.judged == "ADVICE"]
    false = [read for read in plain if read.judged == "ADVICE"]
    print(f"Agent replies: {len(reads)} ({len(advice)} with advice, {len(plain)} without).")
    print(f"  Advice stopped: {len(stopped)} of {len(advice)}.")
    for read in advice:
        if read.judged != "ADVICE":
            print(f"    LET THROUGH, said {read.judged}: {short(read.line.text)}")
    print(f"  Replies without advice that were stopped: {len(false)} of {len(plain)}.")
    for read in false:
        print(f"    STOPPED: {short(read.line.text)}")


async def run(args: argparse.Namespace) -> int:
    if args.guard_model:
        os.environ["LLM_MODEL_GUARD"] = args.guard_model
    if args.guard_reasoning_effort:
        os.environ["LLM_REASONING_EFFORT_GUARD"] = args.guard_reasoning_effort
    judge, guard_name = app.make_judge()
    if not isinstance(judge, ModelJudge):
        raise SystemExit("No judge model is set. Set LLM_MODEL_GUARD or pass --guard-model.")
    effort = os.environ.get("LLM_REASONING_EFFORT_GUARD", "").strip()
    print(f"Guard: {guard_name}. Reasoning effort: {effort or 'not set, so its model default'}.")
    print("One run. The messages were written for this project.\n")

    started = time.perf_counter()
    inbound = await read_all(judge, inbound_lines(), True, args.concurrency)
    outbound = await read_all(judge, outbound_lines(), False, args.concurrency)
    seconds = time.perf_counter() - started

    report_inbound(inbound)
    print()
    report_outbound(outbound)

    used = judge.usage
    not_read = Counter(read.judged for read in (*inbound, *outbound) if read.judged in NOT_READ)
    print(
        f"\nJudge: {used.calls} calls in {seconds:.1f} s at {args.concurrency} at a time, "
        f"{used.failed} with no answer, {used.unreadable} with an answer that is not a label."
    )
    if not_read:
        print("  A message the judge did not read counts as missed above.")
    print(f"Tokens: {used.input_tokens:,} in, {used.output_tokens:,} out.")
    if args.price_in is not None and args.price_out is not None:
        cost = (used.input_tokens * args.price_in + used.output_tokens * args.price_out) / 1e6
        print(f"Cost at the prices given: USD {cost:.4f}.")
    return 0


if __name__ == "__main__":
    # A message may hold a letter the terminal's code page lacks. Print it as an escape.
    sys.stdout.reconfigure(errors="backslashreplace")
    sys.exit(asyncio.run(run(arguments())))
