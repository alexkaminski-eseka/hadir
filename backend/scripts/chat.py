"""Talk to the agent in the terminal, as one of the clinic's patients.

Run from the backend folder:

    uv run --env-file ../.env python scripts/chat.py --check   one small model call, no patient data
    uv run --env-file ../.env python scripts/chat.py           a chat with the agent set in .env
    uv run python scripts/chat.py --agent stub                 the same chat with the keyword stub

You are the patient. Type a message, or one of:

    /form             answer the identity form correctly
    /wrong            answer it with a wrong date of birth
    /tap CHOICE       press a button on the clinic's warning card
    /quit

The chat goes through the real turn pipeline. Each tool the agent calls is
printed with its result. The clinic and the patient are synthetic.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hadir.agents.ports import Agent, AgentTurn, BoundTools  # noqa: E402
from hadir.agents.runner import ConversationRunner  # noqa: E402
from hadir.api import main as app  # noqa: E402
from hadir.engagement.domain.transcript import Message  # noqa: E402
from hadir.scheduling.domain.slot_types import SlotType  # noqa: E402

RUN = "run-chat"
WRONG_DATE_OF_BIRTH = date(1900, 1, 1)
VISITS = {
    "breathing-test": SlotType.SPIROMETRY,
    "new-patient": SlotType.NEW_CONSULT,
    "follow-up": SlotType.FOLLOW_UP,
}
LABELS = {"agent": "agent", "clinic": "clinic (fixed text)", "patient": "patient"}


def in_short(error: Exception) -> str:
    return " ".join(str(error).split())[:300]


class Shown:
    """Prints what the agent does with its tools, and why a turn failed."""

    def __init__(self, agent: Agent) -> None:
        self.agent = agent

    async def reply(self, turn: AgentTurn, tools: BoundTools) -> list[str]:
        def shown(name: str):
            def call(*args: object, **given: object) -> dict:
                result = tools[name](*args, **given)
                named = [f"{key}={value!r}" for key, value in given.items()]
                said = ", ".join([*(repr(value) for value in args), *named])
                outcome = "ok" if result.get("ok") else f"REFUSED: {result.get('code')}"
                print(f"    tool: {name}({said})  [{outcome}]")
                return result

            return call

        try:
            return await self.agent.reply(turn, {name: shown(name) for name in tools})
        except Exception as error:
            print(f"    the agent failed: {type(error).__name__}: {in_short(error)}")
            raise


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chat with the agent as a synthetic patient.")
    parser.add_argument("--agent", choices=sorted(app.AGENT_NAMES), help="default: HADIR_AGENT")
    parser.add_argument("--model", help="use this model in place of LLM_MODEL_AGENT")
    parser.add_argument("--visit", choices=sorted(VISITS), default="breathing-test")
    parser.add_argument("--check", action="store_true", help="make one small model call and stop")
    return parser.parse_args()


async def check(args: argparse.Namespace) -> int:
    """One request with no patient data in it: is the endpoint reachable, and how fast?"""
    from hadir.agents.model import ModelSettings, chat_model

    if args.model:
        os.environ["LLM_MODEL_AGENT"] = args.model
    try:
        settings = ModelSettings.from_env(os.environ)
    except ValueError as error:
        raise SystemExit(f"Cannot check the model: {error}. See .env.example.") from None
    print(f"Calling {settings.model} at {settings.host} ...")
    started = time.perf_counter()
    try:
        answer = await chat_model(settings).ainvoke("Reply with the one word: ready")
    except Exception as error:  # noqa: BLE001 - whatever went wrong, say it and stop
        print(f"It failed: {type(error).__name__}: {in_short(error)}")
        return 1
    used = answer.usage_metadata or {}
    print(f"It answered in {time.perf_counter() - started:.1f} s: {str(answer.content)[:80]!r}")
    print(f"Tokens: {used.get('input_tokens', '?')} in, {used.get('output_tokens', '?')} out.")
    return 0


def show(messages: list[Message]) -> None:
    for message in messages:
        print(f"  {LABELS.get(message.role.value, message.role.value)}: {message.text}")


async def chat(args: argparse.Namespace) -> int:
    if args.agent:
        os.environ["HADIR_AGENT"] = args.agent
    if args.model:
        os.environ["LLM_MODEL_AGENT"] = args.model
    core, data, clinic_date = app.seeded_clinic()
    agent, agent_name = app.make_agent()
    judge, guard_name = app.make_judge()
    runner = ConversationRunner(core, Shown(agent), judge=judge)
    core.prepare_run(clinic_date, RUN)
    appointment = next(
        core.appointments.get(appointment_id)
        for appointment_id in data.demo_appointment_ids
        if core.appointments.get(appointment_id).type is VISITS[args.visit]
    )
    born = next(p.date_of_birth for p in data.patients if p.id == appointment.patient_id)
    conversation = core.engagement.start_outreach(appointment.id, RUN)
    print(f"Answered by: {agent_name}. You are a patient with a {args.visit} visit.")
    print(f"Guard: {guard_name}.")
    print("Commands: /form  /wrong  /tap CHOICE  /quit\n")

    sent = await runner.open(conversation.id)
    while True:
        show(sent)
        card = core.patient.pending_card(conversation.id)
        if card:
            choices = f", choices: {', '.join(card['choices'])}" if card.get("choices") else ""
            print(f"  [on your screen: {card['kind']}{choices}]")
        if conversation.status.value != "ACTIVE":
            print(f"  [the conversation is {conversation.status.value}]")
        try:
            said = (await asyncio.to_thread(input, "you> ")).strip()
        except EOFError:
            said = "/quit"
        if said == "/quit":
            break
        if said == "/form":
            sent = await runner.on_identity_submitted(conversation.id, born)
        elif said == "/wrong":
            sent = await runner.on_identity_submitted(conversation.id, WRONG_DATE_OF_BIRTH)
        elif said.startswith("/tap "):
            sent = await runner.on_acknowledgement(conversation.id, said.removeprefix("/tap "))
        elif said:
            sent = await runner.on_patient_message(conversation.id, said)
        else:
            sent = []

    used = getattr(agent, "usage", None)
    if used is not None:
        print(
            f"\nModel: {used.turns} turns, {used.model_calls} calls, "
            f"{used.input_tokens:,} input tokens, {used.output_tokens:,} output tokens."
        )
    return 0


if __name__ == "__main__":
    chosen = arguments()
    sys.exit(asyncio.run(check(chosen) if chosen.check else chat(chosen)))
