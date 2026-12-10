"""The two demo controls of a run: who plays its patients, and pausing it.

The first half gives the API a small app state built by hand, so each rule is
tested on its own. The second half is the real app, with the keyword stub.

No test here calls a model. Where a model would play the patients, a stand-in
that says the scripted lines is put in its place.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hadir.agents import model
from hadir.agents.model import TRACING_SWITCHES
from hadir.api import main
from hadir.api.state import AppState
from hadir.simulator.model_patient import PatientUsage
from hadir.simulator.patients import Persona, ScriptedPatient
from tests.api.helpers import BASE_URL, JOIN_CODE, KEY, Api, bearer, wait_until
from tests.builders import CLINIC_DAY
from tests.world import World, make_world

SCRIPTED = "scripted personas (simulated)"
BY_A_MODEL = "personas played by a model (vendor/small-model), simulated"
MODEL_KEY = "key-for-tests-only-0123456789"
PATIENTS = "/api/coordinator/patients"
STATUS = "/api/coordinator/status"
RUNS = "/api/coordinator/runs"


# --- a small app state, built by hand ---------------------------------------------


def with_patients_to_choose(api: Api, why_no_model: str | None = None) -> list[str]:
    """Wire the choice the way the real app does: scripted patients, and a model's
    unless there is a reason against them. Returns each choice the simulator was given."""
    given: list[str] = []

    def cast_patients(choice: str) -> str:
        given.append(choice)
        return {"scripted": SCRIPTED, "model": BY_A_MODEL}[choice]

    api.state.patients_choices = {"scripted": None, "model": why_no_model}
    api.state.cast_patients = cast_patients
    api.state.choose_patients("scripted")
    return given


class HeldRun:
    """A run that goes on until the test lets it end. The app notes each time the
    run's patients and clock are held, and each time they are let go."""

    def __init__(self, api: Api, *, ends_when_paused: bool = False, fails: bool = False) -> None:
        self.noted: list[str] = []
        self._over = threading.Event()
        self._ends_when_paused = ends_when_paused
        self._fails = fails
        api.state.start_run = self._run
        api.state.pause_run = self._hold
        api.state.resume_run = lambda: self.noted.append("let go")

    async def _run(self, plan, run_id) -> None:
        while not self._over.is_set():
            await asyncio.sleep(0.005)
        if self._fails:
            raise RuntimeError("a conversation failed")

    def _hold(self) -> None:
        self.noted.append("held")
        if self._ends_when_paused:
            self._over.set()

    def end(self) -> None:
        self._over.set()


def started_run(api: Api) -> tuple[str, str]:
    run = api.client.post(RUNS).json()
    assert run["state"] == "RUNNING"
    return run["run_id"], f"{RUNS}/{run['run_id']}"


def state_of(api: Api, path: str) -> str:
    return api.client.get(path).json()["state"]


# --- who plays the patients ---------------------------------------------------------


def test_the_console_is_told_who_can_play_the_patients(api: Api):
    with_patients_to_choose(api, why_no_model="LLM_MODEL_PERSONA is not set")
    api.login()

    status = api.client.get(STATUS).json()

    assert status["patients_played_by"] == SCRIPTED
    assert status["patients"] == {
        "choice": "scripted",
        "can_change": True,
        "choices": [
            {"value": "scripted", "label": "Scripted", "available": True, "why_not": None},
            {
                "value": "model",
                "label": "Played by a model",
                "available": False,
                "why_not": "LLM_MODEL_PERSONA is not set",
            },
        ],
    }


def test_with_no_simulator_there_is_nothing_to_choose(api: Api):
    api.login()

    status = api.client.get(STATUS).json()
    refused = api.client.post(PATIENTS, json={"choice": "scripted"})

    assert status["patients"] == {"choice": "off", "can_change": False, "choices": []}
    assert (refused.status_code, refused.json()) == (409, {"error": "PATIENTS_NOT_AVAILABLE"})
    assert api.state.patients_choice == "off" and status["patients_played_by"] == "nobody"


def test_the_coordinator_chooses_who_plays_the_patients(api: Api):
    given = with_patients_to_choose(api)
    api.login()

    chosen = api.client.post(PATIENTS, json={"choice": "model"})
    status = api.client.get(STATUS).json()
    run = api.client.post(RUNS).json()

    assert chosen.status_code == 200
    assert chosen.json() == status["patients"]
    assert chosen.json()["choice"] == "model" and chosen.json()["can_change"] is True
    assert [choice["available"] for choice in chosen.json()["choices"]] == [True, True]
    # The simulator was given the patients of the choice, and both answers name them.
    assert given == ["scripted", "model"]
    assert status["patients_played_by"] == run["patients_played_by"] == BY_A_MODEL


def test_choosing_what_is_already_chosen_changes_nothing(api: Api):
    with_patients_to_choose(api)
    api.login()

    again = api.client.post(PATIENTS, json={"choice": "scripted"})

    assert again.status_code == 200 and again.json()["choice"] == "scripted"
    assert api.client.get(STATUS).json()["patients_played_by"] == SCRIPTED


def test_patients_that_are_not_available_cannot_be_chosen(api: Api):
    given = with_patients_to_choose(api, why_no_model="LLM_MODEL_PERSONA is not set")
    api.login()

    refused = api.client.post(PATIENTS, json={"choice": "model"})

    assert (refused.status_code, refused.json()) == (409, {"error": "PATIENTS_NOT_AVAILABLE"})
    status = api.client.get(STATUS).json()
    assert status["patients"]["choice"] == "scripted" and status["patients_played_by"] == SCRIPTED
    assert given == ["scripted"]


@pytest.mark.parametrize("body", [{"choice": "parrots"}, {"choice": "off"}, {"choice": 7}, {}])
def test_patients_the_app_does_not_know_cannot_be_chosen(api: Api, body):
    with_patients_to_choose(api)
    api.login()

    refused = api.client.post(PATIENTS, json=body)

    assert (refused.status_code, refused.json()) == (422, {"error": "INVALID_REQUEST"})
    assert api.state.patients_choice == "scripted"


def test_the_choice_cannot_be_changed_while_a_run_is_in_progress(world: World):
    api = Api(world)
    given = with_patients_to_choose(api)
    held = HeldRun(api)
    with api.client as client:
        api.login()
        _, run = started_run(api)

        def try_to_change() -> tuple[int, dict, bool]:
            answer = client.post(PATIENTS, json={"choice": "model"})
            return answer.status_code, answer.json(), patients_of(client)["can_change"]

        while_running = try_to_change()
        client.post(f"{run}/pause")
        while_paused = try_to_change()
        client.post(f"{run}/resume")
        held.end()
        wait_until(lambda: state_of(api, run) == "FINISHED")
        afterwards = client.post(PATIENTS, json={"choice": "model"})

        assert while_running == while_paused == (409, {"error": "RUN_IN_PROGRESS"}, False)
        assert afterwards.status_code == 200 and afterwards.json()["can_change"] is True
    assert given == ["scripted"]  # the run's patients were never changed


def test_a_choice_made_after_a_run_does_not_rename_who_played_it(api: Api):
    given = with_patients_to_choose(api)
    api.login()
    run = api.client.post(RUNS).json()
    assert run["patients_played_by"] == SCRIPTED

    chosen = api.client.post(PATIENTS, json={"choice": "model"})
    status = api.client.get(STATUS).json()

    # The choice is kept for the run after the next reset. This run keeps its patients.
    assert chosen.status_code == 200 and status["patients"]["choice"] == "model"
    assert status["patients_played_by"] == SCRIPTED
    assert given == ["scripted"]


def test_a_run_blocked_by_quiet_hours_has_not_started_so_its_patients_can_still_change(api: Api):
    given = with_patients_to_choose(api)
    api.login()
    api.world.clock.advance(hours=8)  # 22:00: inside quiet hours
    assert api.client.post(RUNS).json()["state"] == "BLOCKED_BY_QUIET_HOURS"

    chosen = api.client.post(PATIENTS, json={"choice": "model"})

    assert chosen.status_code == 200 and given == ["scripted", "model"]
    assert api.client.get(STATUS).json()["patients_played_by"] == BY_A_MODEL


# --- pausing a run ------------------------------------------------------------------


def test_a_run_can_be_paused_and_resumed(world: World):
    api = Api(world)
    held = HeldRun(api)
    with api.client as client:
        api.login()
        run_id, run = started_run(api)

        paused = client.post(f"{run}/pause")
        assert paused.status_code == 200
        assert paused.json() == {"run_id": run_id, "state": "PAUSED"}
        assert state_of(api, run) == "PAUSED"
        assert client.get(STATUS).json()["run"] == {"run_id": run_id, "state": "PAUSED"}
        assert held.noted == ["held"]

        resumed = client.post(f"{run}/resume")
        assert resumed.status_code == 200
        assert resumed.json() == {"run_id": run_id, "state": "RUNNING"}
        assert state_of(api, run) == "RUNNING"
        assert client.get(STATUS).json()["run"] == {"run_id": run_id, "state": "RUNNING"}

        held.end()
        wait_until(lambda: state_of(api, run) == "FINISHED")
    assert held.noted == ["held", "let go"]


def test_a_pause_or_a_resume_at_the_wrong_moment_is_refused(world: World):
    api = Api(world)
    held = HeldRun(api)

    def ask(path: str) -> tuple[int, dict]:
        answer = api.client.post(path)
        return answer.status_code, answer.json()

    not_found = (404, {"error": "NOT_FOUND"})
    not_running = (409, {"error": "RUN_NOT_RUNNING"})
    not_paused = (409, {"error": "RUN_NOT_PAUSED"})
    with api.client:
        api.login()
        # No run yet: there is nothing to pause.
        assert ask(f"{RUNS}/run-1/pause") == ask(f"{RUNS}/run-1/resume") == not_found
        run_id, run = started_run(api)

        assert ask(f"{run}/resume") == not_paused
        assert ask(f"{RUNS}/run-other/pause") == not_found
        assert ask(f"{run}/pause")[0] == 200
        assert ask(f"{run}/pause") == not_running  # asked twice: refused the second time
        assert ask(f"{RUNS}/run-other/resume") == not_found
        assert state_of(api, run) == "PAUSED"
        assert ask(f"{run}/resume")[0] == 200
        assert ask(f"{run}/resume") == not_paused

        held.end()
        wait_until(lambda: state_of(api, run) == "FINISHED")
        assert ask(f"{run}/pause") == not_running
        assert ask(f"{run}/resume") == not_paused
        assert state_of(api, run) == "FINISHED"
    # Held once and let go once, whatever was asked for.
    assert held.noted == ["held", "let go"]


@pytest.mark.parametrize(("fails", "ends_as"), [(False, "FINISHED"), (True, "FAILED")])
def test_a_run_that_ends_as_it_is_paused_is_over_and_nothing_stays_held(
    world: World, fails: bool, ends_as: str
):
    api = Api(world)
    held = HeldRun(api, ends_when_paused=True, fails=fails)
    with api.client as client:
        api.login()
        _, run = started_run(api)

        assert client.post(f"{run}/pause").status_code == 200
        wait_until(lambda: state_of(api, run) == ends_as)

        # Not paused for ever: the end of the run let go of what the pause held.
        assert held.noted == ["held", "let go"]
        assert client.post(f"{run}/pause").json() == {"error": "RUN_NOT_RUNNING"}
        assert client.post(f"{run}/resume").json() == {"error": "RUN_NOT_PAUSED"}
    assert held.noted == ["held", "let go"]


def test_a_run_with_no_simulated_patients_is_over_at_once_and_cannot_be_paused(api: Api):
    api.login()
    run = api.client.post(RUNS).json()

    refused = api.client.post(f"{RUNS}/{run['run_id']}/pause")

    assert run["state"] == "FINISHED"
    assert (refused.status_code, refused.json()) == (409, {"error": "RUN_NOT_RUNNING"})


def test_a_reset_while_a_run_is_paused_stops_it(world: World):
    api = Api(world)
    HeldRun(api)
    api.state.rebuild = lambda: AppState(
        core=make_world().core, runner=api.state.runner, clinic_date=CLINIC_DAY
    )
    with api.client as client:
        api.login()
        _, run = started_run(api)
        client.post(f"{run}/pause")
        task = api.state.run_task

        assert client.post("/api/coordinator/demo/reset").status_code == 204
        wait_until(task.done)

        assert task.cancelled()
        assert client.get(STATUS).json()["run"] is None
        assert client.get(run).status_code == 404


# --- the real app -------------------------------------------------------------------


@pytest.fixture
def app_settings(monkeypatch) -> None:
    """The real app with the keyword stub. A developer's own shell must not switch on
    a model, a judge, a file or another simulator."""
    monkeypatch.setenv("COORDINATOR_KEY", KEY)
    monkeypatch.setenv("DEMO_JOIN_CODE", JOIN_CODE)
    monkeypatch.setenv("SIM_STEP_SECONDS", "0")
    for name in (
        "HADIR_AGENT",
        "HADIR_SIMULATOR",
        "HADIR_DB",
        "STATIC_DIR",
        "RUN_CONCURRENCY",
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL_AGENT",
        "LLM_MODEL_GUARD",
        "LLM_MODEL_PERSONA",
        "LLM_REASONING_EFFORT_PERSONA",
        *TRACING_SWITCHES,
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def model_settings(app_settings, monkeypatch) -> None:
    """Settings a model could play the patients with. Nothing here opens a connection."""
    monkeypatch.setenv("LLM_BASE_URL", "https://models.example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", MODEL_KEY)
    monkeypatch.setenv("LLM_MODEL_PERSONA", "vendor/small-model")


class StandIn:
    """In place of the patients a model plays: each of them says the scripted lines.

    It notes when the patients were asked for and who was played, so a test can see
    that nothing was built before a run needed it. Nothing is sent anywhere.
    """

    def __init__(self) -> None:
        self.asked_for = 0
        self.played: list[str] = []

    def __call__(self, settings, on_request=None):
        self.asked_for += 1

        def patient(persona: Persona) -> ScriptedPatient:
            self.played.append(persona.key)
            return ScriptedPatient(persona)

        return patient, main.PATIENTS_MODEL.format(model=settings.model), PatientUsage()


@pytest.fixture
def stand_in(model_settings, monkeypatch) -> StandIn:
    patients = StandIn()
    monkeypatch.setattr(main, "model_patients", patients)
    return patients


def started() -> TestClient:
    """The app, started as ``make api`` starts it. Leaving the block stops it."""
    return TestClient(main.create(), base_url=BASE_URL)


def signed_in(client: TestClient) -> TestClient:
    assert client.post("/api/coordinator/session", json={"key": KEY}).status_code == 204
    return client


def patients_of(client: TestClient) -> dict:
    return client.get(STATUS).json()["patients"]


def model_choice(client: TestClient) -> dict:
    return next(choice for choice in patients_of(client)["choices"] if choice["value"] == "model")


def a_finished_run(client: TestClient) -> dict:
    run = client.post(RUNS).json()
    path = f"{RUNS}/{run['run_id']}"
    wait_until(lambda: client.get(path).json()["state"] == "FINISHED", seconds=10)
    return run


# --- the real app: who plays the patients -------------------------------------------


def test_the_setting_gives_the_first_choice_and_a_model_needs_its_settings(app_settings):
    with started() as client:
        status = signed_in(client).get(STATUS).json()

    assert status["patients_played_by"] == SCRIPTED
    assert status["patients"] == {
        "choice": "scripted",
        "can_change": True,
        "choices": [
            {"value": "scripted", "label": "Scripted", "available": True, "why_not": None},
            {
                "value": "model",
                "label": "Played by a model",
                "available": False,
                "why_not": "LLM_BASE_URL, LLM_API_KEY and LLM_MODEL_PERSONA are not set",
            },
        ],
    }


@pytest.mark.parametrize(
    ("missing", "why_not"),
    [
        (("LLM_MODEL_PERSONA",), "LLM_MODEL_PERSONA is not set"),
        (("LLM_API_KEY",), "LLM_API_KEY is not set"),
        (("LLM_BASE_URL", "LLM_MODEL_PERSONA"), "LLM_BASE_URL and LLM_MODEL_PERSONA are not set"),
    ],
)
def test_a_missing_model_setting_is_named_and_the_app_still_starts(
    model_settings, monkeypatch, missing, why_not
):
    for name in missing:
        monkeypatch.setenv(name, "  ")  # set, and empty

    with started() as client:
        signed_in(client)
        refused = client.post(PATIENTS, json={"choice": "model"})

        assert model_choice(client) == {
            "value": "model",
            "label": "Played by a model",
            "available": False,
            "why_not": why_not,
        }
        assert (refused.status_code, refused.json()) == (409, {"error": "PATIENTS_NOT_AVAILABLE"})
        assert a_finished_run(client)["patients_played_by"] == SCRIPTED


def test_a_broken_model_setting_is_named_without_its_value(model_settings, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://models.example.test/v1")
    with started() as client:
        plain_http = model_choice(signed_in(client))
        said = client.get(STATUS).text

    monkeypatch.setenv("LLM_BASE_URL", "https://models.example.test/v1")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    with started() as client:
        tracing = model_choice(signed_in(client))

    assert plain_http["available"] is False and tracing["available"] is False
    assert plain_http["why_not"].startswith("LLM_BASE_URL must be an https address")
    assert "hosted tracing is switched on (LANGSMITH_TRACING)" in tracing["why_not"]
    for value in (MODEL_KEY, "models.example.test", "vendor/small-model"):
        assert value not in said


def test_scripted_patients_play_where_the_model_client_cannot_be_loaded(
    model_settings, monkeypatch
):
    monkeypatch.setitem(sys.modules, "hadir.agents.model", None)  # importing it now fails

    with started() as client:
        choice = model_choice(signed_in(client))
        run = a_finished_run(client)
        ledger = client.get(f"{RUNS}/{run['run_id']}").json()["ledger"]

    assert (choice["available"], choice["why_not"]) == (False, "the model client cannot be loaded")
    assert run["patients_played_by"] == SCRIPTED and ledger["resolved"] > 0


def test_a_model_can_be_chosen_once_its_settings_are_in_order(model_settings, monkeypatch):
    built: list[str] = []
    real = model.patient_model

    def build(settings, **options):
        built.append(settings.model)
        return real(settings, **options)

    monkeypatch.setattr(model, "patient_model", build)

    with started() as client:
        signed_in(client)
        before = patients_of(client)
        chosen = client.post(PATIENTS, json={"choice": "model"})
        status = client.get(STATUS).json()

    assert [choice["available"] for choice in before["choices"]] == [True, True]
    assert before["choice"] == "scripted" and chosen.json()["choice"] == "model"
    assert status["patients_played_by"] == BY_A_MODEL
    # Offering the choice and making it build no model client. Only a run does.
    assert built == []


def test_no_model_patients_are_made_until_a_run_uses_them(stand_in: StandIn):
    with started() as client:
        signed_in(client)
        client.post(PATIENTS, json={"choice": "model"})
        assert (stand_in.asked_for, stand_in.played) == (0, [])

        run = a_finished_run(client)
        ledger = client.get(f"{RUNS}/{run['run_id']}").json()["ledger"]
        listed = client.get("/api/coordinator/conversations").json()["conversations"]

    assert run["patients_played_by"] == BY_A_MODEL
    # Made once, as the first patient was needed, and every patient of the run is theirs.
    assert stand_in.asked_for == 1
    assert len(stand_in.played) == len(listed) >= run["to_contact"]
    assert ledger["resolved"] > 0 and ledger["conversations_completed"] > 0


def test_a_run_keeps_its_patients_and_a_later_choice_waits_for_the_reset(stand_in: StandIn):
    with started() as client:
        signed_in(client)
        run = a_finished_run(client)
        assert run["patients_played_by"] == SCRIPTED and stand_in.played == []

        chosen = client.post(PATIENTS, json={"choice": "model"})
        after_the_run = client.get(STATUS).json()
        assert chosen.status_code == 200 and after_the_run["patients"]["choice"] == "model"
        assert after_the_run["patients_played_by"] == SCRIPTED  # who really played

        # The choice survives the reset, and the next run is played by it.
        assert client.post("/api/coordinator/demo/reset").status_code == 204
        after_the_reset = client.get(STATUS).json()
        assert after_the_reset["run"] is None
        assert after_the_reset["patients"]["choice"] == "model"
        assert after_the_reset["patients_played_by"] == BY_A_MODEL
        again = a_finished_run(client)
        assert again["patients_played_by"] == BY_A_MODEL and len(stand_in.played) > 10

    # It does not survive a restart: the environment decides again.
    with started() as client:
        restarted = signed_in(client).get(STATUS).json()
    assert restarted["patients"]["choice"] == "scripted"
    assert restarted["patients_played_by"] == SCRIPTED


def test_the_app_can_start_with_a_models_patients_and_go_back_to_scripted(
    stand_in: StandIn, monkeypatch
):
    monkeypatch.setenv("HADIR_SIMULATOR", "model")
    with started() as client:
        signed_in(client)
        first = client.get(STATUS).json()
        back = client.post(PATIENTS, json={"choice": "scripted"})
        run = a_finished_run(client)

    assert first["patients"]["choice"] == "model" and first["patients_played_by"] == BY_A_MODEL
    assert [choice["available"] for choice in first["patients"]["choices"]] == [True, True]
    assert back.json()["choice"] == "scripted" and run["patients_played_by"] == SCRIPTED
    assert stand_in.played == []


def test_with_the_simulator_off_the_real_app_offers_no_choice(model_settings, monkeypatch):
    monkeypatch.setenv("HADIR_SIMULATOR", "off")
    with started() as client:
        signed_in(client)
        status = client.get(STATUS).json()
        refused = client.post(PATIENTS, json={"choice": "scripted"})

    assert status["patients"] == {"choice": "off", "can_change": False, "choices": []}
    assert status["patients_played_by"] == "nobody"
    assert (refused.status_code, refused.json()) == (409, {"error": "PATIENTS_NOT_AVAILABLE"})


# --- the real app: pausing ----------------------------------------------------------


def what_has_happened(client: TestClient) -> tuple[int, list[tuple[str, str, int]]]:
    """Every event so far, and how much has been said in each conversation."""
    rows = client.get("/api/coordinator/conversations").json()["conversations"]
    said = [
        (
            row["id"],
            row["status"],
            len(client.get(f"/api/coordinator/conversations/{row['id']}").json()["messages"]),
        )
        for row in rows
    ]
    return client.get(STATUS).json()["events"], said


def clinic_time(client: TestClient) -> datetime:
    return datetime.fromisoformat(client.get(STATUS).json()["clinic_time"])


def test_a_paused_run_stands_still_while_a_live_participant_joins_and_chats(
    app_settings, monkeypatch
):
    monkeypatch.setenv("SIM_STEP_SECONDS", "0.05")  # a patient takes 30 to 70 ms to answer
    with started() as client:
        signed_in(client)
        run = client.post(RUNS).json()
        path = f"{RUNS}/{run['run_id']}"
        assert client.post(f"{path}/pause").json() == {"run_id": run["run_id"], "state": "PAUSED"}
        paused_at = time.monotonic()

        # Nothing happens, and the clinic's clock stands still, for far longer than a
        # simulated patient takes to answer.
        still, stopped_at = what_has_happened(client), clinic_time(client)
        time.sleep(0.3)
        assert what_has_happened(client) == still
        assert clinic_time(client) == stopped_at
        assert client.get(path).json()["state"] == "PAUSED"

        # A live participant joins, and the agent answers them as usual.
        joined = client.post("/api/demo/join", json={"code": JOIN_CODE, "first_name": "Sam"}).json()
        patient = bearer(joined["token"])
        client.post(
            "/api/patient/identity",
            headers=patient,
            json={"date_of_birth": joined["date_of_birth"]},
        )
        for line in ("2", "a"):
            said = client.post("/api/patient/messages", headers=patient, json={"text": line}).json()
        answers = [m["text"] for m in said["messages"] if m["role"] != "patient"]
        assert answers[0].startswith("Done. You are now booked for")

        # Their old time went to someone on the waitlist: a simulated patient, who has
        # not been shown the offer yet and will not be before the resume.
        before = {row[0] for row in still[1]}
        rows = client.get("/api/coordinator/conversations").json()["conversations"]
        (offer,) = [row for row in rows if row["purpose"] == "BACKFILL" and row["id"] not in before]
        offer_path = f"/api/coordinator/conversations/{offer['id']}"
        time.sleep(0.2)
        assert offer["persona"] in ("waitlist_accepts", "waitlist_declines")
        assert client.get(offer_path).json()["messages"] == []
        assert clinic_time(client) == stopped_at

        assert client.post(f"{path}/resume").json() == {"run_id": run["run_id"], "state": "RUNNING"}
        wait_until(lambda: client.get(path).json()["state"] == "FINISHED", seconds=20)
        answered = client.get(offer_path).json()
        ledger = client.get(path).json()["ledger"]
        went_on_by = (clinic_time(client) - stopped_at).total_seconds()
        real_time = time.monotonic() - paused_at

    assert answered["conversation"]["outcome"] in ("OFFER_ACCEPTED", "OFFER_DECLINED")
    assert answered["messages"]
    assert ledger["resolved"] > 0 and ledger["slots_refilled"] > 0
    # The clock went on from where it stopped: the half second it stood still is not in it.
    assert 0 < went_on_by < real_time - 0.4


def test_the_apps_pause_holds_the_clinics_clock_and_the_resume_starts_it_once(app_settings):
    state = main.build_state()
    clock = state.core.clock
    assert state.pause_run is not None and state.resume_run is not None

    state.run_is("PAUSED")
    stopped_at = clock.now()
    time.sleep(0.2)
    assert clock.now() == stopped_at

    before = time.monotonic()
    state.run_is("RUNNING")
    state.resume_run()  # asked again: the clock is going and must not start a second time
    time.sleep(0.05)
    went_on_by = (clock.now() - stopped_at).total_seconds()
    real_time = time.monotonic() - before
    # It counts from the resume. The time it stood still is not made up for. The clock
    # keeps whole microseconds, so its figure may be a rounding above the timer's.
    assert 0 < went_on_by <= real_time + 0.001


def test_the_demo_can_be_reset_while_a_run_is_paused(app_settings, monkeypatch):
    monkeypatch.setenv("SIM_STEP_SECONDS", "30")  # the patients will not have answered
    with started() as client:
        signed_in(client)
        run = client.post(RUNS).json()
        client.post(f"{RUNS}/{run['run_id']}/pause")

        assert client.post("/api/coordinator/demo/reset").status_code == 204

        # A fresh clinic: no run, a clock that is going, and a run that can start.
        fresh = client.get(STATUS).json()
        assert fresh["run"] is None and fresh["patients"]["can_change"] is True
        first = clinic_time(client)
        time.sleep(0.05)
        assert clinic_time(client) > first
        again = client.post(RUNS).json()
        assert again["state"] == "RUNNING" and again["run_id"] != run["run_id"]
        assert client.post(f"{RUNS}/{run['run_id']}/pause").status_code == 404
        assert client.post(f"{RUNS}/{again['run_id']}/pause").status_code == 200
    # Leaving the block stopped the app while that run was paused.


def test_a_run_that_was_paused_when_the_app_stopped_is_shown_as_interrupted(
    app_settings, monkeypatch, tmp_path: Path
):
    monkeypatch.setenv("HADIR_DB", str(tmp_path / "clinic.db"))
    monkeypatch.setenv("SIM_STEP_SECONDS", "30")
    with started() as client:
        run = signed_in(client).post(RUNS).json()
        assert client.post(f"{RUNS}/{run['run_id']}/pause").status_code == 200

    with started() as client:
        status = signed_in(client).get(STATUS).json()

        assert status["run"] == {"run_id": run["run_id"], "state": "INTERRUPTED"}
        # Nothing of it can be resumed, and the clinic's clock is going again.
        assert client.post(f"{RUNS}/{run['run_id']}/resume").json() == {"error": "RUN_NOT_PAUSED"}
        assert client.post(RUNS).status_code == 409
        assert status["patients"]["can_change"] is True
        first = clinic_time(client)
        time.sleep(0.05)
        assert clinic_time(client) > first
