"""The LLM agent: one LangGraph run for each turn.

    context --> model --> tools or locked_tools --> model ... --> end

* ``context`` is code. It reads the conversation's context through the tools.
  Until the identity check has passed it also shows the form itself. The model
  is asked to do neither.
* ``model`` is the only node that is a model.
* ``tools`` runs what the model asked for, on the event loop thread and in the
  order asked. Until the identity check has passed, calls go to
  ``locked_tools`` instead, which holds one tool: handing over to a person.

Nothing is kept between calls. The graph, the tool wrappers and the messages
are built for one turn and dropped, so the pipeline may ask twice for one turn.

Clinic texts do not pass through the model's hands. When the clinic's
preparation text is due, this module sends it as its own message, word for
word, and the model is only told that it was sent.
"""

from __future__ import annotations

import logging
import operator
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from hadir.agents.context import Rendered, render
from hadir.agents.ports import AgentTurn, BoundTools
from hadir.engagement.domain.conversation import Outcome, ReasonCode
from hadir.oversight.domain import EscalationCategory
from hadir.scheduling.application.service import TimeOfDay
from hadir.scheduling.domain.policy import PolicyWarning

logger = logging.getLogger(__name__)

MAX_ROUNDS = 6
PROMPTS = {
    purpose: (Path(__file__).parent / "prompts" / f"{purpose.lower()}.md").read_text("utf-8")
    for purpose in ("OUTREACH", "BACKFILL")
}
# Offered to the model before the identity check has passed, and nothing else is.
LOCKED = ("escalate",)
SENT = (
    "The clinic's preparation text is being sent to the patient as its own message, word for "
    "word. Do not repeat it or reword it."
)
ALREADY_SENT = "The clinic's preparation text was sent earlier in this conversation."


class AgentFailed(RuntimeError):
    """The turn produced nothing that can be sent. The pipeline decides what happens next."""


@dataclass
class Usage:
    """How much the model was used. Counts only, never content."""

    turns: int = 0
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


# --- the tools as the model sees them ---------------------------------------------
# A description and the arguments for each tool. No tool has an argument that names a
# conversation, a patient or an appointment, and one the model makes up is dropped.

_TIMES = Literal[tuple(choice.value for choice in TimeOfDay)]
_REASONS = Literal[tuple(code.value for code in ReasonCode)]
_WARNINGS = Literal[tuple(warning.value for warning in PolicyWarning)]
_CATEGORIES = Literal[
    tuple(
        category.value
        for category in EscalationCategory
        if category is not EscalationCategory.IDENTITY_FAILED  # raised by the system only
    )
]
_OUTREACH_OUTCOMES = Literal[
    Outcome.CONFIRMED.value,
    Outcome.RESCHEDULED.value,
    Outcome.CONVERTED_TO_VIDEO.value,
    Outcome.UNRESOLVED.value,
]
_BACKFILL_OUTCOMES = Literal[
    Outcome.OFFER_ACCEPTED.value, Outcome.OFFER_DECLINED.value, Outcome.UNRESOLVED.value
]


class NoArguments(BaseModel):
    pass


class FindAlternatives(BaseModel):
    date_from: str | None = Field(None, description="First day to search, as YYYY-MM-DD.")
    date_to: str | None = Field(None, description="Last day to search, as YYYY-MM-DD.")
    time_of_day: _TIMES = Field("any", description="The part of the day the patient prefers.")
    requested_start: str | None = Field(
        None,
        description="A time the patient named, as YYYY-MM-DDTHH:MM. It is added if it is free.",
    )


class OneSlot(BaseModel):
    slot_id: str = Field(description="The slot_id of a time this patient was offered.")


class WarnedSlot(BaseModel):
    slot_id: str = Field(description="The slot_id of the offered time that carries the warning.")
    warning: _WARNINGS = Field(description="The warning shown for that time.")


class OfferWarning(BaseModel):
    warning: _WARNINGS = Field(description="The warning shown for the offer.")


class RecordReason(BaseModel):
    reason_code: _REASONS = Field(description="The closest reason.")
    note: str = Field("", description="A few plain words. No names, dates or numbers.")


class Escalate(BaseModel):
    category: _CATEGORIES = Field(description="What kind of matter this is.")
    summary: str = Field(description="One sentence for the clinic's coordinator.")
    suggested_action: str = Field(description="What the coordinator could do next.")


class EndOutreach(BaseModel):
    outcome: _OUTREACH_OUTCOMES = Field(description="How the conversation ended.")


class EndBackfill(BaseModel):
    outcome: _BACKFILL_OUTCOMES = Field(description="How the conversation ended.")


class DeclineOffer(BaseModel):
    reason: str = Field("", description="A few plain words, if the patient gave a reason.")


@dataclass(frozen=True)
class ToolSpec:
    description: str
    arguments: type[BaseModel] = NoArguments


_RECORD_REASON = ToolSpec(
    "Record why the patient might have missed the visit, once they have said.", RecordReason
)
_ESCALATE = ToolSpec(
    "Hand something to a person at the clinic. CLINICAL_QUESTION for anything medical. "
    "DISTRESS if the patient seems unwell or upset. IRREVERSIBLE_ACTION for a cancellation "
    "with no new time. OUT_OF_POLICY_REQUEST for something you may not do, such as telling "
    "the patient about someone else. THIRD_PARTY only if the sender says they are not the "
    "patient: the booking then cannot be changed until the clinic team has looked. "
    "AGENT_UNCERTAIN when you cannot work out how to help.",
    Escalate,
)
# get_context and request_identity_check are missing on purpose: the context node calls them.
OUTREACH: dict[str, ToolSpec] = {
    # The breathing test is named in the tools and never in the prompt: the prompt is
    # sent before the identity check, and these descriptions only after it.
    "confirm_appointment": ToolSpec(
        "Record that the patient will attend as booked. If paired_test_start_label in the "
        "context holds a time, the visit comes with a breathing test then: say so. If "
        "test_to_arrange is true, say that the clinic team will contact them to arrange it. "
        "Refused until the patient has answered your last message."
    ),
    "find_alternatives": ToolSpec(
        "Find other times for this appointment: up to three that the clinic prefers, plus a "
        "time the patient named. Each has a slot_id, a label, a reason and sometimes a warning.",
        FindAlternatives,
    ),
    "request_acknowledgement": ToolSpec(
        "Show the patient the clinic's warning card for an offered time that carries a "
        "warning. They answer with a button. You cannot answer for them.",
        WarnedSlot,
    ),
    "hold_slot": ToolSpec(
        "Reserve a time for a few minutes, before reschedule. It has to be a time the patient "
        "was shown in an earlier message, and they have to have answered since.",
        OneSlot,
    ),
    "reschedule": ToolSpec(
        "Move the appointment to the time that is held. The old time is freed. A video "
        "visit moved to a day on which the clinic does not allow video is in person again: "
        "the result says so. A new patient's breathing test moves with the visit: the "
        "result gives its new time, or says that the clinic team has to arrange one.",
        OneSlot,
    ),
    "convert_to_video": ToolSpec(
        "Change the appointment to a video visit at the same time. The clinic allows it only "
        "for a follow-up within a set number of days of the visit it follows: video_allowed "
        "in the context says whether this visit qualifies, and a refusal says why. "
        "Refused until the patient has answered your last message."
    ),
    "get_prep_instructions": ToolSpec(
        "Send the clinic's preparation instructions for this appointment, if it has any. The "
        "text goes to the patient as its own message, word for word."
    ),
    "record_reason": _RECORD_REASON,
    "escalate": _ESCALATE,
    "end_conversation": ToolSpec(
        "Close a conversation in which nothing was changed: UNRESOLVED. The patient cannot "
        "reply after this. Not needed once the visit is confirmed, moved or changed to video: "
        "the conversation then closes by itself after your message. An outcome that did not "
        "happen is refused.",
        EndOutreach,
    ),
}
BACKFILL: dict[str, ToolSpec] = {
    "get_offer": ToolSpec("Read the time on offer, its status and whether it carries a warning."),
    "request_acknowledgement": ToolSpec(
        "Show the patient the clinic's warning card for the offer. They answer with a button. "
        "You cannot answer for them.",
        OfferWarning,
    ),
    "accept_offer": ToolSpec(
        "Book the offered time for the patient. For a new patient's consult the result "
        "also gives the time of the breathing test that goes with it, or says that the "
        "clinic team has to arrange one. "
        "Refused until the patient has answered your last message."
    ),
    "decline_offer": ToolSpec(
        "Record that the patient does not want the offered time. They stay on the waitlist. "
        "Refused until the patient has answered your last message.",
        DeclineOffer,
    ),
    "record_reason": _RECORD_REASON,
    "escalate": _ESCALATE,
    "end_conversation": ToolSpec(
        "Close a conversation in which the offer was neither accepted nor declined: "
        "UNRESOLVED. Not needed once the offer is accepted or declined: the conversation "
        "then closes by itself after your message. An outcome that did not happen is refused.",
        EndBackfill,
    ),
}


def wrap_tools(
    turn: AgentTurn, tools: BoundTools, clinic_texts: list[str]
) -> dict[str, StructuredTool]:
    """Give each tool of this conversation an async wrapper the framework can call."""
    specs = BACKFILL if turn.purpose == "BACKFILL" else OUTREACH
    sent_before = {message.text for message in turn.history if message.role != "patient"}
    keep_clinic_text = _send_word_for_word(clinic_texts, sent_before)
    return {
        name: StructuredTool.from_function(
            coroutine=_caller(
                name, tools, keep_clinic_text if name == "get_prep_instructions" else None
            ),
            name=name,
            description=spec.description,
            args_schema=spec.arguments,
        )
        for name, spec in specs.items()
        if name in tools
    }


def _caller(
    name: str, tools: BoundTools, after: Callable[[dict[str, Any]], dict[str, Any]] | None
) -> Callable[..., Awaitable[dict[str, Any]]]:
    async def call(**arguments: Any) -> dict[str, Any]:
        # Async on purpose. The framework runs a plain function in a worker thread, and the
        # core refuses a tool that is called from one.
        given = {key: value for key, value in arguments.items() if value is not None}
        result = tools[name](**given)
        return after(result) if after else result

    return call


def _send_word_for_word(
    clinic_texts: list[str], sent_before: set[str]
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Take the clinic's text out of the tool result and queue it to be sent as it is."""

    def after(result: dict[str, Any]) -> dict[str, Any]:
        text = result.get("text") if result.get("ok") and result.get("required") else None
        if not text:
            return result
        if text in sent_before:
            return {"ok": True, "required": True, "sent": False, "note": ALREADY_SENT}
        if text not in clinic_texts:
            clinic_texts.append(text)
        return {"ok": True, "required": True, "sent": True, "note": SENT}

    return after


# --- the graph ----------------------------------------------------------------------


class TurnState(TypedDict):
    # Append only. A reducer that matches messages by ID would let an answer that repeats
    # an ID overwrite an earlier one, and the turn would then end on a tool result.
    messages: Annotated[list[AnyMessage], operator.add]
    rounds: int  # how many times the model has been asked in this turn
    verified: bool  # whether the identity check has passed: it cannot change during a turn


class LLMAgent:
    def __init__(
        self, model: BaseChatModel, *, max_rounds: int = MAX_ROUNDS, usage: Usage | None = None
    ) -> None:
        self._model = model
        self._max_rounds = max_rounds
        self.usage = usage or Usage()

    async def reply(self, turn: AgentTurn, tools: BoundTools) -> list[str]:
        clinic_texts: list[str] = []
        graph = self._graph(turn, tools, wrap_tools(turn, tools, clinic_texts))
        final = await graph.ainvoke(
            {"messages": [], "rounds": 0, "verified": False},
            {"recursion_limit": 2 * self._max_rounds + 4},
        )
        self._count(final)
        last = final["messages"][-1]
        if not isinstance(last, AIMessage):  # only the model's own words are ever sent
            raise AgentFailed("the turn did not end on a message from the model")
        said = _text(last)
        replies = ([said] if said else []) + clinic_texts
        if not replies:
            raise AgentFailed("the model returned no message for the patient")
        return replies

    def _graph(self, turn: AgentTurn, tools: BoundTools, wrapped: dict[str, StructuredTool]) -> Any:
        open_tools = list(wrapped.values())
        locked_tools = [wrapped[name] for name in LOCKED if name in wrapped]
        prompt = PROMPTS["BACKFILL" if turn.purpose == "BACKFILL" else "OUTREACH"]
        model, max_rounds = self._model, self._max_rounds

        async def context(state: TurnState) -> dict[str, Any]:
            known = tools["get_context"]()
            if not known.get("ok"):
                raise AgentFailed(f"no context for this conversation: {known.get('code')}")
            verified = known.get("identity") == "VERIFIED"
            if not verified:
                # The form is shown by code. Whether the model would ask for it does not matter.
                tools["request_identity_check"]()
            return {"messages": _messages(render(prompt, turn, known)), "verified": verified}

        async def ask_model(state: TurnState) -> dict[str, Any]:
            offered = open_tools if state["verified"] else locked_tools
            answer = await model.bind_tools(offered).ainvoke(state["messages"])
            return {"messages": [answer], "rounds": state["rounds"] + 1}

        async def after_model(state: TurnState) -> str:
            if not getattr(state["messages"][-1], "tool_calls", None):
                return END
            if state["rounds"] >= max_rounds:
                # What it asked for in this round is not run.
                raise AgentFailed(f"the model was still calling tools after {max_rounds} rounds")
            return "tools" if state["verified"] else "locked_tools"

        graph = StateGraph(TurnState)
        graph.add_node("context", context)
        graph.add_node("model", ask_model)
        graph.add_node("tools", ToolNode(open_tools))
        graph.add_node("locked_tools", ToolNode(locked_tools))
        graph.add_edge(START, "context")
        graph.add_edge("context", "model")
        graph.add_conditional_edges("model", after_model, ["tools", "locked_tools", END])
        graph.add_edge("tools", "model")
        graph.add_edge("locked_tools", "model")
        return graph.compile()

    def _count(self, final: TurnState) -> None:
        used = [
            message.usage_metadata
            for message in final["messages"]
            if isinstance(message, AIMessage) and message.usage_metadata
        ]
        usage = self.usage
        usage.turns += 1
        usage.model_calls += final["rounds"]
        usage.input_tokens += sum(item.get("input_tokens", 0) for item in used)
        usage.output_tokens += sum(item.get("output_tokens", 0) for item in used)
        logger.info("turn answered in %d model call(s)", final["rounds"])


def _messages(rendered: Rendered) -> list[AnyMessage]:
    kinds = {"system": SystemMessage, "user": HumanMessage, "assistant": AIMessage}
    return [kinds[role](content=text) for role, text in rendered]


def _text(message: AnyMessage) -> str:
    """The words of the model's last message. Some providers return them as a list of parts."""
    content = message.content
    if isinstance(content, str):
        return content.strip()
    parts = [
        part.get("text", "")
        for part in content
        if isinstance(part, dict) and part.get("type") == "text"
    ]
    return "\n".join(part for part in parts if part).strip()
