"""An agent that follows a script instead of a model.

Used by the tests and the terminal walkthrough, and later for replaying a stored
run without LLM calls. It goes through exactly the same pipeline as the LLM
agent, so what the pipeline guarantees can be tested without a model.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from hadir.agents.ports import AgentTurn, BoundTools

Step = Callable[[AgentTurn, BoundTools], list[str]]


class ScriptedAgent:
    def __init__(self, steps: Iterable[Step] = ()) -> None:
        self._steps = iter(steps)
        self.turns: list[AgentTurn] = []

    async def reply(self, turn: AgentTurn, tools: BoundTools) -> list[str]:
        self.turns.append(turn)
        step = next(self._steps, None)
        return [] if step is None else step(turn, tools)


def say(*messages: str) -> Step:
    """A step that sends fixed messages and calls no tools."""
    return lambda turn, tools: list(messages)
