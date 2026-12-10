"""The real entry point: a seeded clinic, the chosen agent, settings from the environment."""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from hadir.agents import model
from hadir.agents.guard.judge import ModelJudge
from hadir.agents.llm_agent import LLMAgent
from hadir.agents.model import TRACING_SWITCHES
from hadir.api import main
from hadir.simulator.model_patient import ModelPatient
from hadir.simulator.patients import FORGOT, ScriptedPatient
from tests.api.helpers import BASE_URL, JOIN_CODE, KEY, bearer, wait_until

MODEL_KEY = "key-for-tests-only-0123456789"


@pytest.fixture(autouse=True)
def no_judge_unless_a_test_names_one(monkeypatch) -> None:
    """The judge is switched on by a setting. A developer's own shell must not switch it on.
    The same goes for patients played by a model."""
    monkeypatch.delenv("LLM_MODEL_GUARD", raising=False)
    monkeypatch.delenv("HADIR_SIMULATOR", raising=False)
    monkeypatch.delenv("HADIR_DB", raising=False)  # these tests keep the clinic in memory


@pytest.fixture
def client(monkeypatch) -> TestClient:
    monkeypatch.setenv("COORDINATOR_KEY", KEY)
    monkeypatch.setenv("DEMO_JOIN_CODE", JOIN_CODE)
    monkeypatch.setenv("ALLOWED_ORIGIN", "https://console.test")
    monkeypatch.delenv("HADIR_AGENT", raising=False)
    monkeypatch.delenv("STATIC_DIR", raising=False)
    monkeypatch.setenv("HADIR_SIMULATOR", "off")  # this test is about one live participant
    return TestClient(main.create(), base_url=BASE_URL)


def test_the_app_will_not_start_without_a_coordinator_key(monkeypatch):
    monkeypatch.delenv("COORDINATOR_KEY", raising=False)
    with pytest.raises(SystemExit, match="COORDINATOR_KEY must be set"):
        main.create()

    monkeypatch.setenv("COORDINATOR_KEY", KEY)
    monkeypatch.setenv("DEMO_JOIN_CODE", "1234")
    with pytest.raises(SystemExit, match="DEMO_JOIN_CODE"):
        main.create()


def test_an_agent_that_does_not_exist_is_refused_by_name(monkeypatch):
    monkeypatch.setenv("COORDINATOR_KEY", KEY)
    monkeypatch.setenv("HADIR_AGENT", "parrot")
    with pytest.raises(SystemExit, match="HADIR_AGENT='parrot' is not an agent. Use 'stub', 'llm'"):
        main.create()


@pytest.fixture
def llm_settings(monkeypatch) -> None:
    """Settings for the LLM agent. Nothing here opens a connection."""
    monkeypatch.setenv("COORDINATOR_KEY", KEY)
    monkeypatch.setenv("HADIR_SIMULATOR", "off")
    monkeypatch.setenv("HADIR_AGENT", "llm")
    monkeypatch.setenv("LLM_BASE_URL", "https://models.example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", MODEL_KEY)
    monkeypatch.setenv("LLM_MODEL_AGENT", "vendor/model-name")
    for switch in TRACING_SWITCHES:
        monkeypatch.delenv(switch, raising=False)


def test_the_app_starts_with_the_llm_agent_and_says_which_model_answers(llm_settings, caplog):
    caplog.set_level(logging.DEBUG)

    state = main.build_state()
    main.create()

    assert isinstance(state.runner._agent, LLMAgent)
    # The console is told what is answering, model included.
    assert state.agent_name == "LLM agent (vendor/model-name)"
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "vendor/model-name at models.example.test" in logged and MODEL_KEY not in logged


@pytest.mark.parametrize("missing", ["LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL_AGENT"])
def test_the_llm_agent_will_not_start_without_its_settings(llm_settings, monkeypatch, missing):
    monkeypatch.delenv(missing)

    with pytest.raises(SystemExit, match=f"Hadir cannot start: the LLM agent needs {missing}"):
        main.create()


def test_the_llm_agent_will_not_start_while_hosted_tracing_is_on(llm_settings, monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")

    with pytest.raises(SystemExit, match="hosted tracing is switched on .LANGSMITH_TRACING."):
        main.create()


def test_the_llm_agent_will_not_send_its_key_over_plain_http(llm_settings, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://models.example.test/v1")

    with pytest.raises(SystemExit, match="LLM_BASE_URL must be an https address") as refused:
        main.create()
    assert MODEL_KEY not in str(refused.value)


def test_the_stub_starts_without_any_model_setting(monkeypatch):
    monkeypatch.setenv("COORDINATOR_KEY", KEY)
    monkeypatch.setenv("HADIR_AGENT", "stub")
    for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL_AGENT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")  # only the LLM agent could send a trace

    assert main.build_state().agent_name == "keyword stub (no LLM)"


def test_the_app_starts_outside_quiet_hours_on_the_next_clinic_day():
    state = main.build_state()
    now = state.core.clock.now()

    assert (state.clinic_date - now.date()).days == 1 and now.hour == 14
    assert state.clinic_date.weekday() in state.core.config.clinic_weekdays
    assert not state.core.config.in_quiet_hours(now.time())


def test_a_whole_visit_through_the_real_app_with_the_stub(client: TestClient):
    assert client.post("/api/coordinator/session", json={"key": KEY}).status_code == 204
    run = client.post("/api/coordinator/runs").json()
    assert run["reserved_for_demo"] == 3 and run["blocked_by_quiet_hours"] is False

    joined = client.post("/api/demo/join", json={"code": JOIN_CODE, "first_name": "Sam"}).json()
    patient = bearer(joined["token"])
    opening = client.get("/api/patient/conversation", headers=patient).json()
    assert opening["messages"][0]["text"].startswith("Hello Sam, this is Hadir Demo Clinic")
    assert opening["pending_card"] == {"kind": "IDENTITY_FORM"}

    def say(text: str) -> list[str]:
        sent = client.post("/api/patient/messages", headers=patient, json={"text": text}).json()
        return [m["text"] for m in sent["messages"] if m["role"] != "patient"]

    client.post(
        "/api/patient/identity", headers=patient, json={"date_of_birth": joined["date_of_birth"]}
    )
    (listing,) = say("2")
    done = say("a")

    assert listing.startswith("Here are the closest times:")
    assert done[0].startswith("Done. You are now booked for")
    ledger = client.get(f"/api/coordinator/ledger?run_id={run['run_id']}").json()
    assert ledger["rescheduled"] == 1 and ledger["slots_freed"] == 1

    # Reset gives a fresh clinic: the old link is dead and a new run can start.
    assert client.post("/api/coordinator/demo/reset").status_code == 204
    assert client.get("/api/patient/conversation", headers=patient).status_code == 401
    assert client.post("/api/coordinator/runs").status_code == 200


def test_a_run_through_the_real_app_is_played_by_simulated_patients(monkeypatch):
    monkeypatch.setenv("COORDINATOR_KEY", KEY)
    monkeypatch.setenv("DEMO_JOIN_CODE", JOIN_CODE)
    monkeypatch.setenv("SIM_STEP_SECONDS", "0")
    monkeypatch.delenv("HADIR_SIMULATOR", raising=False)
    monkeypatch.delenv("HADIR_AGENT", raising=False)

    with TestClient(main.create(), base_url=BASE_URL) as client:
        client.post("/api/coordinator/session", json={"key": KEY})
        run = client.post("/api/coordinator/runs").json()
        assert run["state"] == "RUNNING"
        # The console is told what is answering, so a stub run is never taken for the LLM.
        assert run["answered_by"] == "keyword stub (no LLM)"
        assert run["patients_played_by"] == "scripted personas (simulated)"
        status = f"/api/coordinator/runs/{run['run_id']}"
        wait_until(lambda: client.get(status).json()["state"] == "FINISHED")

        ledger = client.get(status).json()["ledger"]
        listed = client.get("/api/coordinator/conversations").json()["conversations"]
        joined = client.post("/api/demo/join", json={"code": JOIN_CODE, "first_name": "Sam"})
        live = client.get("/api/coordinator/conversations").json()["conversations"][0]

    assert ledger["conversations_completed"] > 0 and ledger["resolved"] > 0
    assert len(listed) >= run["to_contact"] and all(row["persona"] for row in listed)
    # The reserved appointments were left alone, so a live participant can still join.
    assert joined.status_code == 200 and live["persona"] is None


# --- the guard's judge ------------------------------------------------------------


def test_the_guard_is_rules_only_until_a_judge_model_is_named(monkeypatch):
    monkeypatch.setenv("COORDINATOR_KEY", KEY)
    monkeypatch.setenv("LLM_MODEL_GUARD", "   ")

    state = main.build_state()

    assert state.runner._judge is None
    assert state.guard_name == "rules only (no judge model)"


def test_the_app_starts_with_the_judge_and_says_which_model_judges(
    llm_settings, monkeypatch, caplog
):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv("LLM_MODEL_GUARD", "vendor/small-model")

    state = main.build_state()
    main.create()

    assert isinstance(state.runner._judge, ModelJudge)
    assert state.guard_name == "rules and a judge model (vendor/small-model)"
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "the guard's judge calls vendor/small-model at models.example.test" in logged
    assert MODEL_KEY not in logged


def test_the_judge_reads_for_the_keyword_stub_too(llm_settings, monkeypatch):
    monkeypatch.setenv("HADIR_AGENT", "stub")
    monkeypatch.setenv("LLM_MODEL_GUARD", "vendor/small-model")
    monkeypatch.delenv("LLM_MODEL_AGENT")

    state = main.build_state()

    assert isinstance(state.runner._judge, ModelJudge)
    assert state.agent_name == "keyword stub (no LLM)"


@pytest.mark.parametrize("missing", ["LLM_BASE_URL", "LLM_API_KEY"])
def test_the_judge_will_not_start_without_its_settings(llm_settings, monkeypatch, missing):
    monkeypatch.setenv("HADIR_AGENT", "stub")
    monkeypatch.setenv("LLM_MODEL_GUARD", "vendor/small-model")
    monkeypatch.delenv(missing)

    with pytest.raises(SystemExit, match=f"Hadir cannot start: the guard's judge needs {missing}"):
        main.create()


def test_the_judge_will_not_start_while_hosted_tracing_is_on(llm_settings, monkeypatch):
    monkeypatch.setenv("HADIR_AGENT", "stub")
    monkeypatch.setenv("LLM_MODEL_GUARD", "vendor/small-model")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")

    with pytest.raises(SystemExit, match="hosted tracing is switched on"):
        main.create()


def test_the_console_is_told_what_guards_the_conversations(client: TestClient):
    client.post("/api/coordinator/session", json={"key": KEY})

    status = client.get("/api/coordinator/status").json()
    run = client.post("/api/coordinator/runs").json()

    # A run guarded by rules alone is never taken for one that a model also read.
    assert status["guarded_by"] == run["guarded_by"] == "rules only (no judge model)"


# --- who plays the patients of a run ---------------------------------------------


def test_patients_are_scripted_until_the_setting_says_otherwise(monkeypatch):
    monkeypatch.setenv("COORDINATOR_KEY", KEY)
    monkeypatch.setenv("LLM_MODEL_PERSONA", "vendor/small-model")  # named, and not switched on

    state = main.build_state()

    assert state.patients_played_by == "scripted personas (simulated)"
    assert main.make_patients()[0] is ScriptedPatient


def test_a_model_plays_the_patients_when_the_setting_says_so(llm_settings, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv("HADIR_AGENT", "stub")
    monkeypatch.setenv("HADIR_SIMULATOR", "model")
    monkeypatch.setenv("LLM_MODEL_PERSONA", "vendor/small-model")
    monkeypatch.delenv("LLM_MODEL_AGENT")  # the patients have their own model setting

    state = main.build_state()
    patients, name, usage = main.make_patients()

    assert state.patients_played_by == name
    assert name == "personas played by a model (vendor/small-model), simulated"
    assert isinstance(patients(FORGOT), ModelPatient) and usage.calls == 0
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "played by vendor/small-model at models.example.test" in logged
    assert MODEL_KEY not in logged


@pytest.mark.parametrize("missing", ["LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL_PERSONA"])
def test_patients_played_by_a_model_will_not_start_without_their_settings(
    llm_settings, monkeypatch, missing
):
    monkeypatch.setenv("HADIR_AGENT", "stub")
    monkeypatch.setenv("HADIR_SIMULATOR", "model")
    monkeypatch.setenv("LLM_MODEL_PERSONA", "vendor/small-model")
    monkeypatch.delenv(missing)

    wanted = f"Hadir cannot start: a patient played by a model needs {missing}"
    with pytest.raises(SystemExit, match=wanted):
        main.create()


def test_patients_played_by_a_model_will_not_start_while_hosted_tracing_is_on(
    llm_settings, monkeypatch
):
    monkeypatch.setenv("HADIR_SIMULATOR", "model")
    monkeypatch.setenv("LLM_MODEL_PERSONA", "vendor/small-model")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")

    with pytest.raises(SystemExit, match="hosted tracing is switched on"):
        main.create()


def test_a_simulator_the_app_does_not_know_stops_the_start(monkeypatch):
    monkeypatch.setenv("COORDINATOR_KEY", KEY)
    monkeypatch.setenv("HADIR_SIMULATOR", "modle")

    with pytest.raises(SystemExit, match="HADIR_SIMULATOR='modle' is not a simulator"):
        main.create()


def test_with_the_simulator_off_nobody_plays_the_patients(monkeypatch):
    monkeypatch.setenv("COORDINATOR_KEY", KEY)
    monkeypatch.setenv("HADIR_SIMULATOR", "off")

    state = main.build_state()

    assert state.start_run is None and state.patients_played_by == "nobody"


# --- reading the requests of a run ---------------------------------------------


def test_a_run_that_measures_can_read_every_request_each_model_is_sent(llm_settings, monkeypatch):
    """The agent, the judge and the patients' model each get the reader. Nothing is sent here."""
    monkeypatch.setenv("LLM_MODEL_GUARD", "vendor/judge-model")
    monkeypatch.setenv("HADIR_SIMULATOR", "model")
    monkeypatch.setenv("LLM_MODEL_PERSONA", "vendor/patient-model")
    read: list[str] = []
    given: list[object] = []
    for name in ("chat_model", "judge_model", "patient_model"):
        real = getattr(model, name)

        def build(settings, *, real=real, **options):
            given.append(options.get("on_request"))
            return real(settings, **options)

        monkeypatch.setattr(model, name, build)

    main.make_agent(on_request=read.append)
    main.make_judge(on_request=read.append)
    main.make_patients(on_request=read.append)
    main.make_agent()

    assert given[:3] == [read.append] * 3
    assert given[3] is None
    assert read == []


# --- the simulated value on the ledger -------------------------------------------


def test_the_ledger_gives_the_value_protected_only_when_patients_are_simulated(monkeypatch):
    """Who would have attended is known only in a simulation, so the figure is labelled
    as simulated and is absent when nobody simulated answers."""
    monkeypatch.setenv("COORDINATOR_KEY", KEY)
    monkeypatch.setenv("SIM_STEP_SECONDS", "0")
    monkeypatch.delenv("HADIR_AGENT", raising=False)

    def after_a_run(simulator: str) -> tuple[dict, dict]:
        monkeypatch.setenv("HADIR_SIMULATOR", simulator)
        with TestClient(main.create(), base_url=BASE_URL) as client:
            client.post("/api/coordinator/session", json={"key": KEY})
            before = client.get("/api/coordinator/ledger").json()
            run = client.post("/api/coordinator/runs").json()
            status = f"/api/coordinator/runs/{run['run_id']}"
            wait_until(lambda: client.get(status).json()["state"] == "FINISHED")
            return before, client.get(status).json()["ledger"]

    before, played = after_a_run("scripted")
    assert before["protected_aed_simulated"] is None  # no run yet
    assert isinstance(played["protected_aed_simulated"], int)
    assert played["protected_aed_simulated"] > 0
    # It is never more than what was at risk and what was refilled together.
    assert played["protected_aed_simulated"] <= (
        played["at_risk_value_aed"] + played["refilled_value_aed"]
    )

    _, nobody = after_a_run("off")
    assert nobody["protected_aed_simulated"] is None
    assert nobody["at_risk"] > 0
