"""The model adapter: its settings, and what it refuses. No test here opens a connection."""

from __future__ import annotations

import asyncio
import json

import pytest
from langchain_core.messages import AIMessage

from hadir.agents.model import (
    CALL_TIMEOUT_SECONDS,
    REQUIRED,
    TRACING_SWITCHES,
    ModelSettings,
    RequestReader,
    chat_model,
    judge_model,
    one_answer,
    patient_model,
)
from hadir.agents.ports import Answer
from tests.agents.fake_model import ScriptedChatModel, say

KEY = "key-for-tests-only-0123456789"


def env(**changes: str) -> dict[str, str]:
    return {
        "LLM_BASE_URL": "https://models.example.test/v1",
        "LLM_API_KEY": KEY,
        "LLM_MODEL_AGENT": "vendor/model-name",
        **changes,
    }


def test_the_settings_are_read_from_the_environment():
    settings = ModelSettings.from_env(env(LLM_REASONING_EFFORT=" low "))

    assert settings.host == "models.example.test"
    assert (settings.model, settings.reasoning_effort) == ("vendor/model-name", "low")
    assert ModelSettings.from_env(env()).reasoning_effort is None


@pytest.mark.parametrize("name", REQUIRED)
def test_a_missing_setting_is_named_and_no_value_is_shown(name: str):
    with pytest.raises(ValueError, match=name) as refused:
        ModelSettings.from_env(env(**{name: "  "}))

    assert KEY not in str(refused.value)


def test_the_key_is_never_printed():
    settings = ModelSettings.from_env(env())
    model = chat_model(settings)

    assert KEY not in repr(settings) and KEY not in str(settings)
    assert KEY not in repr(model) and KEY not in str(model)


@pytest.mark.parametrize(
    "address",
    [
        "http://models.example.test/v1",  # the key would travel in the clear
        "models.example.test/v1",
        "ftp://models.example.test/v1",
        "https://",
        "http://localhost.example.test/v1",
    ],
)
def test_an_endpoint_that_is_not_https_is_refused(address: str):
    with pytest.raises(ValueError, match="LLM_BASE_URL must be an https address") as refused:
        ModelSettings.from_env(env(LLM_BASE_URL=address))

    assert KEY not in str(refused.value)


@pytest.mark.parametrize(
    "address",
    ["https://models.example.test/v1", "http://localhost:11434/v1", "http://127.0.0.1:8001/v1"],
)
def test_https_is_accepted_and_plain_http_only_on_this_machine(address: str):
    assert ModelSettings.from_env(env(LLM_BASE_URL=address)).base_url == address


@pytest.mark.parametrize("switch", TRACING_SWITCHES)
def test_the_agent_will_not_start_while_hosted_tracing_is_switched_on(switch: str):
    with pytest.raises(ValueError, match=f"hosted tracing is switched on .{switch}."):
        ModelSettings.from_env(env(**{switch: "TRUE"}))

    assert ModelSettings.from_env(env(**{switch: "false"})).model == "vendor/model-name"


def test_the_client_is_built_from_the_settings_with_a_time_limit():
    model = chat_model(ModelSettings.from_env(env(LLM_REASONING_EFFORT="low")))
    plain = chat_model(ModelSettings.from_env(env()))

    assert model.model_name == "vendor/model-name"
    assert model.openai_api_base == "https://models.example.test/v1"
    # One call has to fit inside the pipeline's limit for a whole turn, with one repeat.
    assert model.request_timeout == CALL_TIMEOUT_SECONDS == 20.0 and model.max_retries == 1
    assert model.extra_body == {"reasoning": {"effort": "low"}}
    assert plain.extra_body is None


# --- the guard's judge ------------------------------------------------------------


def guard_settings(**changes: str) -> ModelSettings:
    return ModelSettings.from_env(
        env(**{"LLM_MODEL_GUARD": "vendor/small-model", **changes}),
        model_setting="LLM_MODEL_GUARD",
        effort_setting="LLM_REASONING_EFFORT_GUARD",
        who="the guard's judge",
    )


def test_the_judge_has_its_own_model_setting_at_the_same_endpoint():
    settings = guard_settings(LLM_REASONING_EFFORT="high")

    assert (settings.model, settings.host) == ("vendor/small-model", "models.example.test")
    # The agent's effort is not the judge's: the judge answers with one word.
    assert settings.reasoning_effort is None
    assert guard_settings(LLM_REASONING_EFFORT_GUARD=" none ").reasoning_effort == "none"
    assert ModelSettings.from_env(env(LLM_MODEL_GUARD="vendor/small-model")).model == (
        "vendor/model-name"
    )


@pytest.mark.parametrize("name", ["LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL_GUARD"])
def test_a_judge_without_a_setting_is_refused_by_name(name: str):
    with pytest.raises(ValueError, match=f"the guard's judge needs {name}") as refused:
        guard_settings(**{name: " "})

    assert KEY not in str(refused.value)


def test_the_judge_is_held_to_the_same_rules_for_the_endpoint_and_for_tracing():
    with pytest.raises(ValueError, match="LLM_BASE_URL must be an https address"):
        guard_settings(LLM_BASE_URL="http://models.example.test/v1")
    with pytest.raises(ValueError, match="hosted tracing is switched on"):
        guard_settings(LANGSMITH_TRACING="true")


def test_the_judges_client_has_its_own_time_limit_and_asks_once():
    model = judge_model(guard_settings(), timeout_seconds=8.0)

    assert model.model_name == "vendor/small-model"
    assert model.openai_api_base == "https://models.example.test/v1"
    # A repeat would double the wait of a patient whose message is being read.
    assert (model.request_timeout, model.max_retries) == (8.0, 0)
    assert model.extra_body is None
    assert KEY not in repr(model)

    quick = judge_model(guard_settings(LLM_REASONING_EFFORT_GUARD="none"), timeout_seconds=8.0)
    assert quick.extra_body == {"reasoning": {"effort": "none"}}


# --- the simulated patients' model ------------------------------------------------


def test_the_simulated_patients_have_their_own_model_and_their_own_client():
    settings = ModelSettings.from_env(
        env(LLM_MODEL_PERSONA="vendor/patient-model", LLM_REASONING_EFFORT_PERSONA="low"),
        model_setting="LLM_MODEL_PERSONA",
        effort_setting="LLM_REASONING_EFFORT_PERSONA",
        who="a patient played by a model",
    )

    model = patient_model(settings, timeout_seconds=20.0)

    assert model.model_name == "vendor/patient-model"
    assert model.openai_api_base == "https://models.example.test/v1"
    # Nobody waits on a simulated patient, so a failed call is repeated once.
    assert (model.request_timeout, model.max_retries) == (20.0, 1)
    assert model.extra_body == {"reasoning": {"effort": "low"}}
    assert KEY not in repr(model)


def test_one_answer_sends_the_instructions_and_the_text_and_no_tools():
    model = ScriptedChatModel(steps=[say(" NONE\n", input_tokens=140, output_tokens=2)])

    answer = asyncio.run(one_answer(model)("Label the message.", "BEGIN\nhello\nEND"))

    assert answer == Answer("NONE", input_tokens=140, output_tokens=2)
    (request,) = model.requests
    assert [(m.type, m.content) for m in request.messages] == [
        ("system", "Label the message."),
        ("human", "BEGIN\nhello\nEND"),
    ]
    assert request.tools == []


def test_one_answer_reads_words_that_come_back_in_parts():
    parts = [{"type": "reasoning", "text": "thinking"}, {"type": "text", "text": "DISTRESS"}]
    model = ScriptedChatModel(steps=[AIMessage(content=parts)])

    answer = asyncio.run(one_answer(model)("Label the message.", "hello"))

    assert answer == Answer("DISTRESS")


# --- reading the requests ---------------------------------------------------------


def test_a_request_reader_is_given_every_request_as_the_provider_would_get_it():
    """A run that measures the agent searches these texts for patient data."""
    read: list[str] = []
    model = ScriptedChatModel(
        steps=[say("Hello Sana."), say("NONE")], callbacks=[RequestReader(read.append)]
    )

    def look_up(day: str) -> str:
        """Find the free times on a day."""
        return day

    asyncio.run(
        model.bind_tools([look_up]).ainvoke([("system", "Be brief."), ("user", "Hi مرحبا")])
    )
    asyncio.run(one_answer(model)("Label the message.", "BEGIN\nhello\nEND"))

    assert len(read) == 2
    with_tools, plain = (json.loads(text) for text in read)
    assert [m["data"]["content"] for m in with_tools["messages"]] == ["Be brief.", "Hi مرحبا"]
    assert [tool["function"]["name"] for tool in with_tools["tools"]] == ["look_up"]
    assert "Find the free times on a day." in read[0]
    assert "مرحبا" in read[0]  # written as it is, so a search finds it
    assert plain["tools"] == [] and "Label the message." in read[1]


def test_each_client_can_be_given_a_request_reader_and_has_none_otherwise():
    read: list[str] = []
    settings = ModelSettings.from_env(env())

    for build in (chat_model, judge_model, patient_model):
        extra = {} if build is chat_model else {"timeout_seconds": 8.0}
        watched = build(settings, on_request=read.append, **extra)
        (reader,) = watched.callbacks
        assert isinstance(reader, RequestReader)
        assert build(settings, **extra).callbacks is None
    assert read == []  # building a client sends nothing
