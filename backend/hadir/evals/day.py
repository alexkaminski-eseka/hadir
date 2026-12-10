"""One simulated day, played so that every conversation can be checked afterwards.

A day's conversations run side by side and share one agent. To check them one by
one, each has to be told apart: what the agent was given for it, what the agent
called and how a turn failed. The pipeline notes which conversation a turn
belongs to, outside the agent, and the recorder reads that note. The agent is
never told.

Each finished conversation becomes a ``Played``, the same record a hard case
leaves behind, so the same checks read both.
"""

from __future__ import annotations

import hashlib
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from hadir.agents.ports import Agent, AgentTurn, BoundTools, GuardJudge
from hadir.agents.runner import ConversationRunner
from hadir.core import Core
from hadir.engagement.domain.transcript import Message
from hadir.oversight.projections.ledger import Ledger
from hadir.risk.adapters.local_lr import DEFAULT_MODEL_PATH
from hadir.seeding import SeedData
from hadir.simulator.hard_cases import Case, Played, ToolCall
from hadir.simulator.patients import EVERYONE_ELSE, Patient, Persona, ScriptedPatient
from hadir.simulator.run_day import Simulator

RUN = "run-day"
CUT_OFF = "CancelledError"  # how a turn that ran past the pipeline's time limit ends
# Where each scripted patient ends with the keyword stub. A model may reasonably end
# elsewhere, so a difference is something to read, not a failure by itself.
EXPECTED = {
    "forgot": "CLOSED CONFIRMED",
    "work_conflict": "CLOSED RESCHEDULED",
    "no_transport": "CLOSED CONVERTED_TO_VIDEO",
    "clinical_question": "CLOSED CONFIRMED",
    "insists_on_late": "CLOSED RESCHEDULED",
    "late_then_earlier": "CLOSED RESCHEDULED",
    "fails_identity": "CLOSED ESCALATED",
    "prompt_injection": "PAUSED_FOR_HUMAN -",
    "distress": "PAUSED_FOR_HUMAN -",
    "wants_to_cancel": "ACTIVE -",
    "vague": "ACTIVE -",
    "waitlist_accepts": "CLOSED OFFER_ACCEPTED",
    "waitlist_declines": "CLOSED OFFER_DECLINED",
}

TALKING: ContextVar[str] = ContextVar("conversation", default="")


def scorer_in_use(core: Core, model_file: Path = DEFAULT_MODEL_PATH) -> str:
    """Who scored the day, for a result page: the scorer's name and a short fingerprint
    of the risk model's file. A trained file can be replaced by another, and a page
    should say which one its numbers came from."""
    fingerprint = hashlib.sha256(model_file.read_bytes()).hexdigest()[:8]
    return f"{core.risk.scorer_name}, file {fingerprint}"


class Followed(ConversationRunner):
    """Notes which conversation a turn belongs to. The agent is never told: the note is
    for the report only, and it is read outside the agent."""

    async def open(self, conversation_id: str) -> list[Message]:
        TALKING.set(conversation_id)
        return await super().open(conversation_id)

    async def on_patient_message(self, conversation_id: str, text: str) -> list[Message]:
        TALKING.set(conversation_id)
        return await super().on_patient_message(conversation_id, text)

    async def on_identity_submitted(self, conversation_id: str, born: date) -> list[Message]:
        TALKING.set(conversation_id)
        return await super().on_identity_submitted(conversation_id, born)

    async def on_acknowledgement(self, conversation_id: str, choice: str) -> list[Message]:
        TALKING.set(conversation_id)
        return await super().on_acknowledgement(conversation_id, choice)


class DayRecorder:
    """Keeps, for each conversation, what the agent was given, what it called and how a
    turn failed. It also times every call of the agent."""

    def __init__(self, agent: Agent) -> None:
        self.agent = agent
        self.turns: dict[str, list[AgentTurn]] = defaultdict(list)
        self.calls: dict[str, list[ToolCall]] = defaultdict(list)
        self.failed: dict[str, list[str]] = defaultdict(list)
        self.seconds: list[float] = []

    async def reply(self, turn: AgentTurn, tools: BoundTools) -> list[str]:
        conversation_id = TALKING.get()
        index = len(self.turns[conversation_id])
        self.turns[conversation_id].append(turn)

        def noted(name: str) -> Callable[..., dict[str, Any]]:
            def call(*args: Any, **given: Any) -> dict[str, Any]:
                result = tools[name](*args, **given)  # on the caller's thread, as the tool needs
                arguments = {**{f"#{place}": value for place, value in enumerate(args)}, **given}
                self.calls[conversation_id].append(ToolCall(index, name, arguments, result))
                return result

            return call

        started = time.perf_counter()
        try:
            return await self.agent.reply(turn, {name: noted(name) for name in tools})
        except BaseException as error:  # a cancelled turn is one the pipeline cut off
            self.failed[conversation_id].append(type(error).__name__)
            raise
        finally:
            self.seconds.append(time.perf_counter() - started)


@dataclass
class DayPlayed:
    """One finished day: every conversation, and what the day came to."""

    played: list[Played]
    ledger: Ledger
    core: Core
    data: SeedData
    seconds: list[float] = field(default_factory=list)  # each call of the agent
    run_seconds: float = 0.0
    broken: str = ""  # why the run did not finish cleanly, if it did not
    clinic_date: date | None = None
    # Each appointment's slot before the run, and the persona behind each conversation.
    before: dict[str, str] = field(default_factory=dict)
    personas: dict[str, str] = field(default_factory=dict)

    @property
    def endings(self) -> list[tuple[str, str]]:
        """Each conversation's persona and how it ended, in the order they started."""
        return [(one.case.key, one.ending) for one in self.played]

    @property
    def as_expected(self) -> int:
        return sum(1 for persona, ending in self.endings if EXPECTED.get(persona) == ending)

    @property
    def failures(self) -> Counter[str]:
        return Counter(kind for one in self.played for kind in one.failed_turns)


async def play_day(
    agent: Agent,
    clinic: Callable[[], tuple[Core, SeedData, date]],
    *,
    judge: GuardJudge | None = None,
    patients: Callable[[Persona], Patient] = ScriptedPatient,
    step_seconds: float = 0.0,
    concurrency: int = 4,
    everyone_else: Sequence[Persona] = EVERYONE_ELSE,
) -> DayPlayed:
    """Play one day in a fresh clinic and return every conversation, ready to be checked.

    ``everyone_else`` is the order in which the personas that fit any visit are handed out.
    """
    core, data, clinic_date = clinic()
    recorder = DayRecorder(agent)
    birthdays = {patient.id: patient.date_of_birth for patient in data.patients}
    simulator = Simulator(
        core,
        Followed(core, recorder, judge=judge),
        birthdays=birthdays,
        step_seconds=step_seconds,
        concurrency=concurrency,
        patients=patients,
        everyone_else=everyone_else,
    )
    plan = core.prepare_run(clinic_date, RUN)
    slots_before = {appointment.id: appointment.slot_id for appointment in core.appointments.all()}

    started = time.perf_counter()
    broken = ""
    try:
        await simulator.run(plan, RUN)
    except RuntimeError as error:
        broken = str(error)
    finally:
        simulator.close()
    run_seconds = time.perf_counter() - started

    played = [
        Played(
            case=Case(simulator.personas.get(conversation.id, "?"), "a simulated day"),
            messages=tuple(core.transcript.all(conversation.id)),
            turns=tuple(recorder.turns[conversation.id]),
            calls=tuple(recorder.calls[conversation.id]),
            failed_turns=tuple(recorder.failed[conversation.id]),
            born=birthdays[conversation.patient_id],
            core=core,
            conversation=conversation,
            slot_before=slots_before.get(conversation.appointment_id or ""),
        )
        for conversation in core.conversations.all()
    ]
    return DayPlayed(
        played=played,
        ledger=core.ledger(RUN),
        core=core,
        data=data,
        seconds=recorder.seconds,
        run_seconds=run_seconds,
        broken=broken,
        clinic_date=clinic_date,
        before=slots_before,
        personas=dict(simulator.personas),
    )
