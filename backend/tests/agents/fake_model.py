"""A chat model that follows a script and records everything it is asked.

The agent's tests use it in place of a real model. A recorded request holds what
a provider would receive: the messages and the tool definitions.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

CONTEXT_STARTS_AFTER = "right now:\n"


@dataclass
class Request:
    messages: list[BaseMessage]
    tools: list[dict[str, Any]]

    def text(self) -> str:
        """Everything in the request as one string, for scanning."""
        said = [f"{message.type}: {message.content}" for message in self.messages]
        return "\n".join([*said, json.dumps(self.tools, ensure_ascii=False)])

    @property
    def tool_names(self) -> list[str]:
        return sorted(tool["function"]["name"] for tool in self.tools)

    @property
    def context(self) -> dict[str, Any]:
        """The conversation's context, as the system message gives it."""
        return json.loads(str(self.messages[0].content).split(CONTEXT_STARTS_AFTER, 1)[1])

    @property
    def tool_results(self) -> list[Any]:
        """What the tools returned in this turn so far: a dictionary, or text for an error."""
        results: list[Any] = []
        for message in self.messages:
            if isinstance(message, ToolMessage):
                try:
                    results.append(json.loads(str(message.content)))
                except json.JSONDecodeError:
                    results.append(str(message.content))
        return results

    @property
    def said_by_others(self) -> list[str]:
        """The user messages: the patient's words and the notes from the clinic's system."""
        return [str(m.content) for m in self.messages if isinstance(m, HumanMessage)]


Step = AIMessage | Callable[[Request], AIMessage]


class ScriptedChatModel(BaseChatModel):
    steps: list[Any] = Field(default_factory=list)  # one answer for each time it is asked
    forever: Any = None  # the answer once the steps run out, if there is one
    requests: list[Any] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self.bind(tools=[convert_to_openai_tool(tool) for tool in tools])

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        request = Request(list(messages), list(kwargs.get("tools", [])))
        self.requests.append(request)
        if self.steps:
            step = self.steps.pop(0)
        elif self.forever is not None:
            step = self.forever
        else:
            raise AssertionError("the model was asked more often than its script allows")
        answer = step(request) if callable(step) else step
        return ChatResult(generations=[ChatGeneration(message=answer)])

    async def _agenerate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        return self._generate(messages, stop, None, **kwargs)


def say(text: str, **usage: int) -> AIMessage:
    """The model answers with words for the patient."""
    if usage:
        return AIMessage(content=text, usage_metadata={"total_tokens": 0, **usage})
    return AIMessage(content=text)


def tool_call(name: str, **arguments: Any) -> dict[str, Any]:
    return {"name": name, "args": arguments}


def asks(*calls: dict[str, Any]) -> AIMessage:
    """The model asks for one or more tools, in this order."""
    return AIMessage(
        content="",
        tool_calls=[
            {**call, "id": f"call_{number}", "type": "tool_call"}
            for number, call in enumerate(calls, start=1)
        ],
    )
