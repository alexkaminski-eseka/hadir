"""The one place that talks to a model provider.

No other file in the backend imports a model client or an HTTP client, and a
test checks that. The endpoint is a setting, so whoever deploys the app decides
where a conversation is sent. With real patient data that has to be a model
hosted in the country. This app does not check where the endpoint is.

Hosted tracing would send every conversation to a second service, so the app
refuses to start while it is switched on.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, messages_to_dict
from langchain_openai import ChatOpenAI

from hadir.agents.ports import Answer, AskModel

# The framework sends traces to its hosted service when one of these is "true".
TRACING_SWITCHES = (
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING",
    "LANGCHAIN_TRACING_V2",
)
ENDPOINT = ("LLM_BASE_URL", "LLM_API_KEY")
REQUIRED = (*ENDPOINT, "LLM_MODEL_AGENT")
# One model call, in seconds. The turn pipeline cuts the whole turn at 30.
CALL_TIMEOUT_SECONDS = 20.0
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")
# Something that reads each request a model is sent, as text. Used to scan a run.
ReadRequest = Callable[[str], None]


@dataclass(frozen=True)
class ModelSettings:
    base_url: str
    api_key: str = field(repr=False)  # never printed, logged or put in an error
    model: str
    reasoning_effort: str | None = None

    @property
    def host(self) -> str:
        return urlsplit(self.base_url).hostname or ""

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str],
        *,
        model_setting: str = "LLM_MODEL_AGENT",
        effort_setting: str = "LLM_REASONING_EFFORT",
        who: str = "the LLM agent",
    ) -> ModelSettings:
        """Read the settings for one job. An error names the variable and never a value.

        Each job has its own model and its own reasoning effort, at the one endpoint.
        The agent's settings are the default.
        """
        refuse_hosted_tracing(env)
        missing = [name for name in (*ENDPOINT, model_setting) if not env.get(name, "").strip()]
        if missing:
            raise ValueError(f"{who} needs {', '.join(missing)}")
        settings = cls(
            base_url=env["LLM_BASE_URL"].strip(),
            api_key=env["LLM_API_KEY"].strip(),
            model=env[model_setting].strip(),
            reasoning_effort=env.get(effort_setting, "").strip() or None,
        )
        scheme = urlsplit(settings.base_url).scheme
        local = settings.host in LOCAL_HOSTS
        if not settings.host or not (scheme == "https" or (scheme == "http" and local)):
            # The key travels with every request, so it never goes over a network in the clear.
            raise ValueError("LLM_BASE_URL must be an https address (http only for localhost)")
        return settings


def refuse_hosted_tracing(env: Mapping[str, str]) -> None:
    switched_on = [name for name in TRACING_SWITCHES if env.get(name, "").strip().lower() == "true"]
    if switched_on:
        raise ValueError(
            f"hosted tracing is switched on ({', '.join(switched_on)}). It would send every "
            "conversation to another service. Switch it off"
        )


def _effort(settings: ModelSettings) -> dict[str, Any]:
    """The reasoning effort as the endpoint takes it, when one is set."""
    if not settings.reasoning_effort:
        return {}
    return {"extra_body": {"reasoning": {"effort": settings.reasoning_effort}}}


class RequestReader(BaseCallbackHandler):
    """Hands every request to a reader, as the text a provider is sent: the messages and
    the tool definitions. It changes nothing and keeps nothing.

    A run that measures the agent uses it to search every request for patient data.
    """

    run_inline = True  # on the caller's thread, so the reader needs no lock

    def __init__(self, read: ReadRequest) -> None:
        self._read = read

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[list[BaseMessage]], **kwargs: Any
    ) -> None:
        tools = (kwargs.get("invocation_params") or {}).get("tools") or []
        for batch in messages:
            sent = {"messages": messages_to_dict(batch), "tools": tools}
            self._read(json.dumps(sent, ensure_ascii=False, default=str))


def _readers(on_request: ReadRequest | None) -> list[BaseCallbackHandler] | None:
    return [RequestReader(on_request)] if on_request is not None else None


def chat_model(settings: ModelSettings, *, on_request: ReadRequest | None = None) -> ChatOpenAI:
    """A client for an OpenAI-compatible chat endpoint. Building it opens no connection."""
    # Most turns are a tool call or two. A model that thinks at length misses the turn limit.
    extra = _effort(settings)
    return ChatOpenAI(
        model=settings.model,
        base_url=settings.base_url,
        api_key=settings.api_key,
        timeout=CALL_TIMEOUT_SECONDS,
        # A model call that fails changed nothing, so it is always safe to repeat.
        max_retries=1,
        callbacks=_readers(on_request),
        **extra,
    )


def judge_model(
    settings: ModelSettings, *, timeout_seconds: float, on_request: ReadRequest | None = None
) -> ChatOpenAI:
    """A client for the guard's judge: one short question, asked once.

    A repeat would double the wait of the patient whose message is being read, and a
    judge that does not answer stops nothing. Its reasoning effort is its own setting:
    a model told not to reason answers sooner, and may label worse.
    """
    return ChatOpenAI(
        model=settings.model,
        base_url=settings.base_url,
        api_key=settings.api_key,
        timeout=timeout_seconds,
        max_retries=0,
        callbacks=_readers(on_request),
        **_effort(settings),
    )


def patient_model(
    settings: ModelSettings, *, timeout_seconds: float, on_request: ReadRequest | None = None
) -> ChatOpenAI:
    """A client for the simulated patients: one chat message at a time.

    Nobody waits on a simulated patient, and a call that fails changed nothing, so it
    is repeated once.
    """
    return ChatOpenAI(
        model=settings.model,
        base_url=settings.base_url,
        api_key=settings.api_key,
        timeout=timeout_seconds,
        max_retries=1,
        callbacks=_readers(on_request),
        **_effort(settings),
    )


def one_answer(model: BaseChatModel) -> AskModel:
    """Ask a model one thing and get its words back: no tools and no history.

    This keeps the framework out of the guard and the simulator: each is given a plain
    function.
    """

    async def ask(instructions: str, text: str) -> Answer:
        reply = await model.ainvoke([("system", instructions), ("user", text)])
        used = reply.usage_metadata or {}
        return Answer(
            _words(reply.content), used.get("input_tokens", 0), used.get("output_tokens", 0)
        )

    return ask


def _words(content: Any) -> str:
    """The words of an answer. Some providers return them as a list of parts."""
    if isinstance(content, str):
        return content.strip()
    parts = [
        part.get("text", "")
        for part in content
        if isinstance(part, dict) and part.get("type") == "text"
    ]
    return "\n".join(part for part in parts if part).strip()
