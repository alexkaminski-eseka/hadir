"""A running API over the seeded test clinic, with a scripted agent in place of a model."""

from __future__ import annotations

import json
import time
from collections.abc import Callable

from fastapi.testclient import TestClient

from hadir.agents.ports import AgentTurn, BoundTools
from hadir.agents.runner import ConversationRunner
from hadir.api.app import create_app
from hadir.api.settings import Settings
from hadir.api.state import AppState
from hadir.scheduling.domain.slot_types import SlotType
from hadir.shared.clock import FakeClock
from tests.builders import CLINIC_DAY, NOW
from tests.world import World

KEY = "coordinator-key-for-tests"
JOIN_CODE = "join-code-for-tests"
ORIGIN = "https://console.test"
BASE_URL = "https://testserver"
OPENING = (
    "Hello from Hadir Demo Clinic about an upcoming appointment. Please confirm your date of birth."
)


class FlowAgent:
    """A small scripted agent: ask for identity, list other times on request, then book
    the first one once the patient has chosen it."""

    async def reply(self, turn: AgentTurn, tools: BoundTools) -> list[str]:
        context = tools["get_context"]()
        if context["identity"] != "VERIFIED":
            tools["request_identity_check"]()
            return [OPENING]
        last = turn.history[-1]
        if last.role == "system":
            return ["Thanks, you are verified."]
        if "another" in last.text:
            slot = tools["find_alternatives"]()["alternatives"][0]
            return [f"The first free time is {slot['start_label']}. Shall I book it?"]
        if "first" in last.text and context["offered"]:
            slot = context["offered"][0]
            assert tools["hold_slot"](slot["slot_id"])["ok"]
            assert tools["reschedule"](slot["slot_id"])["ok"]
            return [f"Done. You are booked for {slot['start_label']}."]
        return ["How can I help with your booking?"]


def new_state(world: World) -> AppState:
    return AppState(
        core=world.core,
        runner=ConversationRunner(world.core, FlowAgent()),
        clinic_date=CLINIC_DAY,
    )


class Api:
    def __init__(self, world: World, **settings) -> None:
        self.world = world
        self.wall = FakeClock(NOW)  # real time, as the API sees it: sessions and rate limits
        self.settings = Settings(
            coordinator_key=KEY, allowed_origin=ORIGIN, demo_join_code=JOIN_CODE, **settings
        )
        self.state = new_state(world)
        self.app = create_app(self.state, self.settings, wall_clock=self.wall)
        self.client = TestClient(self.app, base_url=BASE_URL)

    def login(self) -> None:
        assert self.client.post("/api/coordinator/session", json={"key": KEY}).status_code == 204

    def join(self, first_name: str = "Sam") -> dict:
        response = self.client.post(
            "/api/demo/join", json={"code": JOIN_CODE, "first_name": first_name}
        )
        assert response.status_code == 200, response.text
        return response.json()

    def patient_for(self, slot_type: SlotType) -> tuple[dict, str]:
        """A patient with a chat link, the way the simulator or a real link would create one."""
        conversation = self.world.start(self.world.demo_appointment(slot_type))
        token = self.world.core.tokens.issue(conversation.id)
        return bearer(token), conversation.id

    def rebook_as_a_participant(self) -> dict:
        """Join, pass the identity form and move the appointment. Returns the join details."""
        joined = self.join("Sam")
        headers = bearer(joined["token"])
        self.client.post(
            "/api/patient/identity",
            headers=headers,
            json={"date_of_birth": joined["date_of_birth"]},
        )
        for line in ("Can we do another day?", "Yes, the first one please."):
            moved = self.client.post("/api/patient/messages", headers=headers, json={"text": line})
        assert moved.json()["messages"][-1]["text"].startswith("Done."), moved.text
        return joined


def bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def read_stream(response) -> list[dict]:
    return [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith('data: {"seq"')
    ]


def wait_until(condition: Callable[[], object], seconds: float = 3.0) -> None:
    """Poll for something a background task is expected to do."""
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting for the background task"
        time.sleep(0.01)
