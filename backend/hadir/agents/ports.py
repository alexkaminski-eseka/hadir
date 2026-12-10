"""The seam between the turn pipeline and whatever produces the agent's words.

The LLM agent implements ``Agent``. The pipeline around it,
in ``runner.py``, does not change: gates, guard, limits and the transcript are
the same whether the agent is a model, a script or a recording.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from hadir.agents.guard.rules import GuardVerdict

# Tools as the agent sees them: already tied to one conversation. The model never
# sees a conversation id and has no argument through which to supply one.
BoundTools = Mapping[str, Callable[..., dict[str, Any]]]


@dataclass(frozen=True)
class AgentMessage:
    role: str  # "patient", "agent", "clinic" or "system"
    text: str


@dataclass(frozen=True)
class AgentTurn:
    """Everything the agent is given for one turn. Nothing else reaches the model."""

    purpose: str  # "OUTREACH" or "BACKFILL"
    history: tuple[AgentMessage, ...]
    directive: str | None = None  # an instruction from the guard for this turn only


class Agent(Protocol):
    async def reply(self, turn: AgentTurn, tools: BoundTools) -> list[str]:
        """Return the messages to send. Call tools as needed along the way."""
        ...


class GuardJudge(Protocol):
    """The guard's second layer: a small model for what rules cannot decide.

    A verdict with a category (inbound) or with ``blocked`` (outbound) is acted on, as
    a rule's would be. Any other verdict is only recorded: it says the judge could not
    read the message. A judge never raises.
    """

    async def check_inbound(self, text: str) -> GuardVerdict | None: ...

    async def check_outbound(self, text: str, *, verified: bool) -> GuardVerdict | None: ...


@dataclass(frozen=True)
class Answer:
    """A model's words for one question, and what the question used. Counts, no content."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0


# Ask a model one thing: its instructions, then one text. No tools and no history.
AskModel = Callable[[str, str], Awaitable[Answer]]
