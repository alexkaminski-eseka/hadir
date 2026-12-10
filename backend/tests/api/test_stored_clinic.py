"""The real app with its clinic kept in a file: stop it, start it, and reset it."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hadir.api import main
from tests.api.helpers import BASE_URL, JOIN_CODE, KEY, bearer, wait_until


@pytest.fixture
def database(monkeypatch, tmp_path: Path) -> Path:
    path = tmp_path / "clinic.db"
    monkeypatch.setenv("HADIR_DB", str(path))
    monkeypatch.setenv("COORDINATOR_KEY", KEY)
    monkeypatch.setenv("DEMO_JOIN_CODE", JOIN_CODE)
    monkeypatch.setenv("SIM_STEP_SECONDS", "0")
    for name in ("HADIR_AGENT", "HADIR_SIMULATOR", "LLM_MODEL_GUARD", "STATIC_DIR"):
        monkeypatch.delenv(name, raising=False)
    return path


def started() -> TestClient:
    """The app, started as ``make api`` starts it. Leaving the block stops it."""
    return TestClient(main.create(), base_url=BASE_URL)


def signed_in(client: TestClient) -> TestClient:
    assert client.post("/api/coordinator/session", json={"key": KEY}).status_code == 204
    return client


def a_finished_run(client: TestClient) -> dict:
    run = client.post("/api/coordinator/runs").json()
    status = f"/api/coordinator/runs/{run['run_id']}"
    wait_until(lambda: client.get(status).json()["state"] == "FINISHED")
    return run


def what_the_console_shows(client: TestClient) -> dict:
    conversations = client.get("/api/coordinator/conversations").json()["conversations"]
    return {
        "grid": client.get("/api/coordinator/grid").json(),
        "ledger": client.get("/api/coordinator/ledger").json(),
        "escalations": client.get("/api/coordinator/escalations").json(),
        "conversations": conversations,
        "said": [
            client.get(f"/api/coordinator/conversations/{row['id']}").json()["messages"]
            for row in conversations
        ],
    }


def test_an_app_that_starts_again_picks_up_the_clinic_where_it_stopped(database: Path):
    with started() as client:
        run = a_finished_run(signed_in(client))
        before = what_the_console_shows(client)
    assert before["ledger"]["resolved"] > 0 and before["escalations"]["escalations"]
    # What marks a conversation as simulated, and the figure that needs to know it.
    assert all(row["persona"] for row in before["conversations"])
    assert before["ledger"]["protected_aed_simulated"] is not None

    with started() as client:
        signed_in(client)
        status = client.get("/api/coordinator/status").json()

        assert what_the_console_shows(client) == before
        assert status["run"] == {"run_id": run["run_id"], "state": "FINISHED"}
        # The day is not contacted a second time.
        assert client.post("/api/coordinator/runs").status_code == 409
        # A coordinator goes on where they were: the first card in the queue is resolved.
        card = before["escalations"]["escalations"][0]
        resolved = client.post(
            f"/api/coordinator/escalations/{card['escalation_id']}/resolve",
            json={"decision": "RESOLVED"},
        )
        assert resolved.status_code == 200

    with started() as client:
        waiting = signed_in(client).get("/api/coordinator/escalations").json()["escalations"]
        assert card["escalation_id"] not in [each["escalation_id"] for each in waiting]
        assert len(waiting) == len(before["escalations"]["escalations"]) - 1


def test_the_clinics_clock_goes_on_from_the_last_thing_that_happened(database: Path):
    with started() as client:
        a_finished_run(signed_in(client))
    first = main.build_state()
    last_event = first.core.log.all()[-1].occurred_at
    try:
        assert first.core.clock.now() >= last_event
    finally:
        first.core.close()


def test_a_run_that_was_going_when_the_app_stopped_is_shown_as_interrupted(
    database: Path, monkeypatch
):
    monkeypatch.setenv("SIM_STEP_SECONDS", "30")  # the patients will not have answered
    with started() as client:
        run = signed_in(client).post("/api/coordinator/runs").json()
        assert run["state"] == "RUNNING"

    with started() as client:
        status = signed_in(client).get("/api/coordinator/status").json()

        assert status["run"] == {"run_id": run["run_id"], "state": "INTERRUPTED"}
        assert client.get(f"/api/coordinator/runs/{run['run_id']}").json()["ledger"]["at_risk"] > 0
        assert client.post("/api/coordinator/runs").status_code == 409


def test_a_patients_link_does_not_outlive_the_app(database: Path):
    """Only the hash of a link is ever kept, and only in memory."""
    with started() as client:
        signed_in(client).post("/api/coordinator/runs")
        joined = client.post("/api/demo/join", json={"code": JOIN_CODE, "first_name": "Sam"}).json()
        patient = bearer(joined["token"])
        assert client.get("/api/patient/conversation", headers=patient).status_code == 200

    with started() as client:
        assert client.get("/api/patient/conversation", headers=patient).status_code == 401
    assert joined["token"].encode() not in database.read_bytes()
    assert joined["date_of_birth"].encode() not in database.read_bytes()


def test_a_live_participant_keeps_their_name_and_their_place(database: Path):
    with started() as client:
        signed_in(client).post("/api/coordinator/runs")
        for name in ("Sam", "Lee"):
            client.post("/api/demo/join", json={"code": JOIN_CODE, "first_name": name})
        before = client.get("/api/coordinator/conversations").json()["conversations"]

    with started() as client:
        signed_in(client)
        after = client.get("/api/coordinator/conversations").json()["conversations"]

        assert [row["patient_name"] for row in after] == [row["patient_name"] for row in before]
        live = {row["id"] for row in before if row["persona"] is None}
        names = sorted(row["patient_name"].split()[0] for row in after if row["id"] in live)
        assert names == ["Lee", "Sam"]
        assert client.get("/api/coordinator/status").json()["live_join"]["used"] == 2
        for name in ("Kim", "Max"):  # one place is left, and only one
            last = client.post("/api/demo/join", json={"code": JOIN_CODE, "first_name": name})
        assert last.status_code == 409 and last.json() == {"error": "NO_PLACES_LEFT"}


def test_a_demo_reset_starts_the_file_over(database: Path):
    with started() as client:
        a_finished_run(signed_in(client))
        assert client.post("/api/coordinator/demo/reset").status_code == 204

        fresh = client.get("/api/coordinator/ledger").json()
        assert fresh["at_risk"] == 0 and fresh["conversations_completed"] == 0
        assert client.get("/api/coordinator/status").json()["run"] is None

    with started() as client:  # and it is the fresh clinic that is picked up
        signed_in(client)
        assert client.get("/api/coordinator/ledger").json()["at_risk"] == 0
        assert client.get("/api/coordinator/conversations").json()["conversations"] == []
        assert client.post("/api/coordinator/runs").status_code == 200


def test_a_file_from_another_clinic_day_is_started_over(database: Path, monkeypatch):
    with started() as client:
        a_finished_run(signed_in(client))
    state = main.build_state()
    state.core.store.note("clinic", "2020-01-01 seed 1")  # as if it were an old file
    state.core.close()

    with started() as client:
        signed_in(client)
        assert client.get("/api/coordinator/status").json()["run"] is None
        assert client.get("/api/coordinator/conversations").json()["conversations"] == []


def test_without_a_file_the_clinic_lives_in_memory_and_starts_fresh(database: Path, monkeypatch):
    monkeypatch.setenv("HADIR_DB", "  ")
    with started() as client:
        a_finished_run(signed_in(client))

    with started() as client:
        assert signed_in(client).get("/api/coordinator/status").json()["run"] is None
    assert not database.exists()
