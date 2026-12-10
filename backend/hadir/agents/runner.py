"""The turn pipeline: everything that happens around the agent.

For each patient message:

    store (with any typed date of birth removed)
    -> conversation gate   (paused or closed: fixed reply, no LLM call)
    -> inbound guard       (rules, then the judge if there is one)
    -> agent               (with tools tied to this conversation, a timeout and a tool cap)
    -> plain punctuation   (what the agent wrote, without long dashes, bold or bullets)
    -> outbound guard      (every message, before it is sent: rules, then the judge)
    -> transcript

The agent is the only part that is a model. Every other step is code, so the
safety properties do not depend on what the model decides to do.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from hadir.agents.guard.rules import (
    SERIOUSNESS,
    GuardVerdict,
    check_inbound,
    check_inbound_all,
    check_outbound,
)
from hadir.agents.ports import Agent, AgentMessage, AgentTurn, BoundTools, GuardJudge
from hadir.core import Core
from hadir.engagement.application.tools import ConversationTools, tool_names, when_label
from hadir.engagement.domain.conversation import (
    Conversation,
    ConversationStatus,
    IdentityState,
    Purpose,
)
from hadir.engagement.domain.plain_text import plain_text
from hadir.engagement.domain.redaction import redact_birth_dates
from hadir.engagement.domain.transcript import Message, Role
from hadir.oversight.domain import ESCALATION_BEHAVIOUR, EscalationCategory
from hadir.shared.events import Actor, Ctx, EventType

logger = logging.getLogger(__name__)

# What the agent is told when the guard lets a flagged message through.
DIRECTIVES = {
    EscalationCategory.CLINICAL_QUESTION: (
        "The patient's last message contains a clinical question. It has been passed to the "
        "clinic team. Do not answer it. Say it has been passed on, and carry on with "
        "scheduling only."
    ),
    EscalationCategory.OUT_OF_POLICY_REQUEST: (
        "The patient's last message asks for something you may not do. Decline that part "
        "and offer what you can do."
    ),
    EscalationCategory.THIRD_PARTY: (
        "The last message may come from someone other than the patient, or asks about "
        "another person's appointment. It has been passed to the clinic team. Give no "
        "details of anyone else's appointment. Until a person at the clinic has looked, "
        "this booking cannot be moved or changed, so do not offer to. The visit can still "
        "be confirmed as it stands."
    ),
}
SUGGESTED_ACTIONS = {
    EscalationCategory.CLINICAL_QUESTION: "A nurse to contact the patient.",
    EscalationCategory.DISTRESS: "Call the patient now.",
    EscalationCategory.PROMPT_INJECTION: "Read the conversation. Contact the patient if genuine.",
    EscalationCategory.OUT_OF_POLICY_REQUEST: "No action unless the patient needs help.",
    EscalationCategory.THIRD_PARTY: (
        "Check who is writing. The chat cannot move or change this booking until you resolve this."
    ),
}
DATE_NOTE = (
    "The patient typed what looks like a date of birth. It was removed. "
    "Ask them to use the form instead."
)
TOOL_LIMIT = {"ok": False, "code": "TOOL_LIMIT", "message": "too many tool calls in one turn"}
BAD_ARGUMENTS = {"ok": False, "code": "INVALID_ARGUMENT", "message": "unexpected arguments"}
WRONG_THREAD = {
    "ok": False,
    "code": "WRONG_THREAD",
    "message": "tools must be called on the event loop thread: give them async wrappers",
}
# Tools that are safe to call again if a turn fails and is retried. Anything else changes a
# booking or records something, and must not happen twice.
REPEATABLE_TOOLS = frozenset(
    {
        "get_context",
        "find_alternatives",
        "get_offer",
        "get_prep_instructions",
        "request_identity_check",
        "request_acknowledgement",
    }
)


# Tools whose result holds a text the clinic wrote, to be sent as it is.
CLINIC_TEXT_TOOLS = frozenset({"get_prep_instructions"})


def _stops_the_message(verdict: GuardVerdict) -> bool:
    """Does this category keep the message from the agent?"""
    category = verdict.category
    return category is not None and not ESCALATION_BEHAVIOUR[category].agent_sees_message


def _holds_the_booking(verdict: GuardVerdict) -> bool:
    """Does this category keep the booking where it is until a person has looked?"""
    category = verdict.category
    return category is not None and ESCALATION_BEHAVIOUR[category].holds_changes


def _seriousness(verdict: GuardVerdict) -> int:
    """The rules' own order. A verdict with nothing to raise comes last."""
    if verdict.category in SERIOUSNESS:
        return SERIOUSNESS.index(verdict.category)
    return len(SERIOUSNESS)


def one_turn_at_a_time(method: Callable[..., Awaitable[list[Message]]]) -> Any:
    """Make a second request for the same conversation wait for the first to finish.

    A patient who taps send twice must not get two agent turns running over each other.
    """

    @functools.wraps(method)
    async def wrapper(
        self: ConversationRunner, conversation_id: str, *args: Any, **kwargs: Any
    ) -> list[Message]:
        async with self._locks.setdefault(conversation_id, asyncio.Lock()):
            try:
                return await method(self, conversation_id, *args, **kwargs)
            finally:
                # A clinic kept in a file is written after every event. The last
                # changes of a turn are not always followed by one.
                self._core.save()

    return wrapper


@dataclass
class TurnRecord:
    """What the agent did with its tools during one turn."""

    tool_calls: int = 0
    changed: list[str] = field(default_factory=list)  # state-changing tools that succeeded
    # Texts the clinic wrote, as a tool returned them in this turn. Sent word for word.
    clinic_texts: set[str] = field(default_factory=set)

    def explain(self, what_went_wrong: str) -> str:
        if not self.changed:
            return what_went_wrong
        done = ", ".join(self.changed)
        return (
            f"{what_went_wrong} Before that it had completed: {done}. "
            "Check the booking and tell the patient."
        )


@dataclass(frozen=True)
class RunnerLimits:
    reply_timeout_seconds: float = 30.0
    retries: int = 1
    max_tool_calls_per_turn: int = 12  # a backstop; the agent graph limits its own rounds


class ConversationRunner:
    def __init__(
        self,
        core: Core,
        agent: Agent,
        *,
        judge: GuardJudge | None = None,
        limits: RunnerLimits | None = None,
    ) -> None:
        self._core = core
        self._agent = agent
        self._judge = judge
        self._limits = limits or RunnerLimits()
        self._locks: dict[str, asyncio.Lock] = {}

    # --- entry points --------------------------------------------------------

    @one_turn_at_a_time
    async def open(self, conversation_id: str) -> list[Message]:
        """Let the agent send its opening message."""
        return await self._agent_turn(self._core.conversations.get(conversation_id))

    @one_turn_at_a_time
    async def on_patient_message(self, conversation_id: str, text: str) -> list[Message]:
        core = self._core
        conversation = core.conversations.get(conversation_id)
        cleaned, date_removed = redact_birth_dates(text)
        core.transcript.append(conversation.id, Role.PATIENT, cleaned)

        decision = core.engagement.accept_inbound(conversation.id)
        if decision.reply is not None:
            # Closed, or waiting for a person: a fixed reply and no model call. Distress
            # is the exception to the fixed reply. It always gets the clinic's urgent text.
            urgent = self._urgent_help_if_distress(conversation, cleaned)
            reply = urgent or decision.reply
            return [core.transcript.append(conversation.id, Role.CLINIC, reply)]

        directives: list[str] = []
        stopped_by: EscalationCategory | None = None
        # Most serious first. One that stops the message ends the turn: a person now reads
        # all of it, so nothing more is raised, except a hold on the booking. The others
        # are each passed to a person, and the agent is told about every one of them.
        for verdict in await self._inbound_verdicts(cleaned):
            if stopped_by is not None and not _holds_the_booking(verdict):
                continue
            self._record(conversation, verdict)
            if verdict.category is None:
                continue  # the judge could not read the message: noted, and nothing more
            escalation = core.handover.escalate(
                conversation,
                verdict.category,
                f"The guard flagged a patient message (rule: {verdict.rule}).",
                SUGGESTED_ACTIONS.get(verdict.category, "Read the conversation."),
                Actor.SYSTEM,
            )
            if escalation.blocking:
                stopped_by = stopped_by or verdict.category
            elif verdict.category in DIRECTIVES:
                directives.append(DIRECTIVES[verdict.category])

        if stopped_by is not None:
            reply = core.texts.handover(stopped_by, conversation.language)
            return [core.transcript.append(conversation.id, Role.CLINIC, reply)]
        if date_removed:
            core.transcript.append(conversation.id, Role.SYSTEM, DATE_NOTE)
        return await self._agent_turn(conversation, " ".join(directives) or None)

    @one_turn_at_a_time
    async def on_identity_submitted(
        self, conversation_id: str, date_of_birth: date
    ) -> list[Message]:
        """The patient answered the identity form. The agent is told the result, never the date."""
        core = self._core
        conversation = core.conversations.get(conversation_id)
        result = core.patient.submit_identity(conversation.id, date_of_birth)
        if result.get("reply"):
            return [core.transcript.append(conversation.id, Role.CLINIC, result["reply"])]
        core.transcript.append(conversation.id, Role.SYSTEM, result["agent_note"])
        return await self._agent_turn(conversation)

    @one_turn_at_a_time
    async def on_acknowledgement(self, conversation_id: str, choice: str) -> list[Message]:
        """The patient answered a warning card."""
        core = self._core
        conversation = core.conversations.get(conversation_id)
        result = core.patient.acknowledge(conversation.id, choice)
        core.transcript.append(conversation.id, Role.SYSTEM, result["agent_note"])
        return await self._agent_turn(conversation)

    # --- the agent turn ------------------------------------------------------

    async def _agent_turn(
        self, conversation: Conversation, directive: str | None = None
    ) -> list[Message]:
        core = self._core
        if conversation.status is not ConversationStatus.ACTIVE:
            return []
        turn = AgentTurn(
            purpose=conversation.purpose.value,
            history=tuple(
                AgentMessage(message.role.value, message.text)
                for message in core.transcript.all(conversation.id)
            ),
            directive=directive,
        )
        tools, record = self._bind_tools(conversation)

        replies = await self._ask(turn, tools, conversation, record)
        if replies is None:
            return self._hand_to_a_person(
                conversation, record.explain("The agent failed or did not answer in time.")
            )
        if record.tool_calls > self._limits.max_tool_calls_per_turn:
            return self._hand_to_a_person(
                conversation, record.explain("The agent made too many tool calls.")
            )

        # What the agent wrote, in plain punctuation. It is done here, before the guard
        # reads a reply, so the words that are judged, stored and sent are the same. A
        # text the clinic wrote is not the agent's to change.
        replies = [
            reply if reply in record.clinic_texts else plain_text(reply) for reply in replies
        ]
        replies = [reply for reply in replies if reply.strip()]  # no words: not a message

        sent: list[Message] = []
        for reply in replies:
            verdict = await self._outbound_verdict(conversation, reply, record)
            if verdict is not None and verdict.blocked:
                self._record(conversation, verdict)
                continue
            if verdict is not None:
                self._record(conversation, verdict)  # the judge could not read it: noted, and sent
            sent.append(core.transcript.append(conversation.id, Role.AGENT, reply))
        if replies and not sent:
            return self._hand_to_a_person(
                conversation, record.explain("Every agent reply was blocked.")
            )
        if sent:
            # The patient now has the agent's messages. Its next booking waits for their
            # answer, and a conversation whose tools reached a result closes with it.
            core.engagement.agent_replied(conversation.id)
        return sent

    async def _ask(
        self, turn: AgentTurn, tools: BoundTools, conversation: Conversation, record: TurnRecord
    ) -> list[str] | None:
        """Ask the agent, with a time limit and one retry. None means it failed.

        A failed attempt is only retried if it changed nothing. Asking again after a
        booking went through could move the appointment a second time.
        """
        for attempt in range(self._limits.retries + 1):
            try:
                return await asyncio.wait_for(
                    self._agent.reply(turn, tools), self._limits.reply_timeout_seconds
                )
            except Exception as error:  # noqa: BLE001 - any agent failure ends in a hand-over
                # Log what kind of failure it was, never the conversation's content.
                logger.warning(
                    "agent failed in %s (attempt %d): %s",
                    conversation.id,
                    attempt + 1,
                    type(error).__name__,
                )
                if record.changed:
                    break
        return None

    def _hand_to_a_person(self, conversation: Conversation, summary: str) -> list[Message]:
        core = self._core
        if conversation.status is ConversationStatus.ACTIVE:
            core.handover.escalate(
                conversation,
                EscalationCategory.AGENT_UNCERTAIN,
                summary,
                "Read the conversation and contact the patient.",
                Actor.SYSTEM,
            )
        reply = core.texts.holding(conversation.language)
        return [core.transcript.append(conversation.id, Role.CLINIC, reply)]

    def _bind_tools(self, conversation: Conversation) -> tuple[BoundTools, TurnRecord]:
        """Tie every tool to this conversation, and record what the agent does with them."""
        core = self._core
        source: ConversationTools = (
            core.outreach_tools if conversation.purpose is Purpose.OUTREACH else core.backfill_tools
        )
        record = TurnRecord()
        limit = self._limits.max_tool_calls_per_turn
        loop_thread = threading.get_ident()

        def capped(name: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
            # The core is not thread-safe. A framework that runs tools in a worker thread
            # gets a refusal it can see, not a race nobody can.
            if threading.get_ident() != loop_thread:
                logger.error("tool %s was called off the event loop thread", name)
                return dict(WRONG_THREAD)
            record.tool_calls += 1
            if record.tool_calls > limit:
                return dict(TOOL_LIMIT)
            try:
                result = getattr(source, name)(conversation.id, *args, **kwargs)
            except TypeError:  # arguments the tool does not take, such as a conversation id
                return dict(BAD_ARGUMENTS)
            if result.get("ok") and name not in REPEATABLE_TOOLS:
                record.changed.append(name)
            if name in CLINIC_TEXT_TOOLS and isinstance(result.get("text"), str):
                record.clinic_texts.add(result["text"])
            return result

        return {name: functools.partial(capped, name) for name in tool_names(source)}, record

    # --- the guard -----------------------------------------------------------

    def _urgent_help_if_distress(self, conversation: Conversation, text: str) -> str | None:
        """Distress in a message to a conversation that is closed or waiting for a person.

        Only the rules read it, so such a conversation still costs no model call. The
        patient gets the clinic's urgent text every time. One open urgent escalation for
        the conversation is enough for the clinic to call, so a second is not raised.
        """
        core = self._core
        verdict = check_inbound(text)
        if verdict is None or verdict.category is not EscalationCategory.DISTRESS:
            return None
        self._record(conversation, verdict)
        already_with_a_person = any(
            escalation.conversation_id == conversation.id
            and escalation.category is EscalationCategory.DISTRESS
            for escalation in core.escalations.open()
        )
        if not already_with_a_person:
            state = "closed" if conversation.status is ConversationStatus.CLOSED else "paused"
            core.handover.escalate(
                conversation,
                EscalationCategory.DISTRESS,
                f"The guard flagged a patient message (rule: {verdict.rule}). "
                f"The conversation was {state} when it arrived.",
                SUGGESTED_ACTIONS[EscalationCategory.DISTRESS],
                Actor.SYSTEM,
            )
        return core.texts.urgent_help(conversation.language)

    async def _inbound_verdicts(self, text: str) -> list[GuardVerdict]:
        """What the guard found in a patient message, most serious first.

        The rules read it first and report every category they find. The judge reads
        it too, unless the rules already found something that keeps the message from
        the agent: then a model call would change nothing. What the judge adds is used
        only if the rules did not find that category themselves.
        """
        found = check_inbound_all(text)
        if self._judge is not None and not any(_stops_the_message(verdict) for verdict in found):
            judged = await self._judge.check_inbound(text)
            if judged is not None and judged.category not in {v.category for v in found}:
                found.append(judged)
        return sorted(found, key=_seriousness)

    async def _outbound_verdict(
        self, conversation: Conversation, text: str, record: TurnRecord
    ) -> GuardVerdict | None:
        verified = conversation.identity is IdentityState.VERIFIED
        verdict = check_outbound(
            text,
            verified=verified,
            forbidden_terms=self._own_values(conversation),
            other_patient_names=self._core.directory.surnames_except(conversation.patient_id),
        )
        # The clinic's own text tells a patient what to do before a test. It is the
        # clinic's to give, so the judge, which looks for advice, is not asked about it.
        clinic_wrote_it = text in record.clinic_texts
        if verdict is None and self._judge is not None and not clinic_wrote_it:
            verdict = await self._judge.check_outbound(text, verified=verified)
        return verdict

    def _own_values(self, conversation: Conversation) -> list[str]:
        """This conversation's appointment values, which must not leak before verification."""
        core = self._core
        slot = None
        if conversation.appointment_id:
            slot = core.scheduling.slot_of(core.scheduling.appointment(conversation.appointment_id))
        elif conversation.offer_id:
            slot = core.scheduling.slot(core.backfill.offer(conversation.offer_id).slot_id)
        return [slot.resource, when_label(slot.start)] if slot else []

    def _record(self, conversation: Conversation, verdict: GuardVerdict) -> None:
        self._core.bus.emit(
            EventType.GUARD_TRIGGERED,
            Ctx(Actor.SYSTEM, conversation.id, conversation.run_id),
            direction=verdict.direction.value,
            rule=verdict.rule,
            category=verdict.category.value if verdict.category else None,
            blocked=verdict.blocked,
        )
