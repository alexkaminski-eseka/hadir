"""Canary scan of the requests themselves.

The core-level scan searches what the tools return. This one puts the LLM agent
in the pipeline, with a scripted model in place of a real one, drives the main
flows, and searches every request a provider would have received: the system
message, the conversation, the tool results and the tool definitions.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine
from typing import Any

from hadir.agents.llm_agent import LLMAgent
from hadir.agents.runner import ConversationRunner
from hadir.engagement.domain.conversation import ConversationStatus, Outcome
from hadir.scheduling.domain.slot_types import SlotType
from tests.agents.fake_model import Request, ScriptedChatModel, Step, asks, say, tool_call
from tests.builders import CLINIC_DAY
from tests.security.test_canary_scan import MARKER, dob_forms
from tests.world import NEXT_DAY, WRONG_DOB, World


class Flows:
    def __init__(self, world: World) -> None:
        self.world = world
        self.model = ScriptedChatModel()
        self.runner = ConversationRunner(world.core, LLMAgent(self.model))
        self.sent: list[str] = []

    def turn(self, coroutine: Coroutine[Any, Any, list[Any]], *steps: Step) -> None:
        """Run one turn. The model is asked exactly as often as the script says."""
        self.model.steps.extend(steps)
        self.sent.extend(message.text for message in asyncio.run(coroutine))
        assert self.model.steps == [], "the model was asked less often than the script expects"


def book_the_earliest_offered(request: Request):
    slot_id = request.context["offered"][0]["slot_id"]
    return asks(
        tool_call("hold_slot", slot_id=slot_id),
        tool_call("reschedule", slot_id=slot_id),
        tool_call("get_prep_instructions"),
        tool_call("record_reason", reason_code="WORK_CONFLICT", note="a meeting at that time"),
    )


def run_the_main_flows(world: World) -> Flows:
    core, flows = world.core, Flows(world)
    runner, turn = flows.runner, flows.turn
    core.prepare_run(CLINIC_DAY, "run-test")

    # 1. A date of birth typed into the chat, a wrong form, a right one, a clinical
    #    question answered with the clinic's preparation text, then a reschedule with a
    #    reason. The reschedule closes the conversation: the model never asks for that.
    first = world.start(world.demo_appointment(SlotType.SPIROMETRY))
    old_slot_id = world.demo_appointment(SlotType.SPIROMETRY).slot_id
    born = world.dob(first.patient_id)
    turn(runner.open(first.id), say("Hello, this is the clinic. Please fill in the form below."))
    turn(
        runner.on_patient_message(first.id, f"It is me, born {born:%d/%m/%Y}. Or {born}."),
        say("Please use the form below, not the chat."),
    )
    turn(runner.on_identity_submitted(first.id, WRONG_DOB), say("That did not match. Try again."))
    turn(runner.on_identity_submitted(first.id, born), say("Thank you. Does the time suit you?"))
    turn(
        runner.on_patient_message(first.id, "I have a meeting then. Can I change it?"),
        asks(tool_call("find_alternatives", time_of_day="any")),
        say("I can offer two other times. Which one suits you?"),
    )
    turn(
        runner.on_patient_message(first.id, "Should I stop my inhaler before the test?"),
        asks(tool_call("get_prep_instructions")),
        say("I have passed that to the clinic team. The clinic's instructions follow."),
    )
    turn(
        runner.on_patient_message(first.id, "The first one, please."),
        book_the_earliest_offered,
        say("Done. You are rebooked."),
    )
    assert first.outcome is Outcome.RESCHEDULED

    # 2. The freed slot goes to someone on the waitlist.
    waiting = world.backfill_conversation_for(old_slot_id)
    turn(runner.open(waiting.id), say("Hello, this is the clinic. Please fill in the form below."))
    turn(
        runner.on_identity_submitted(waiting.id, world.dob(waiting.patient_id)),
        asks(tool_call("get_offer")),
        say("An earlier time has opened. Would you like it?"),
    )
    turn(
        runner.on_patient_message(waiting.id, "Yes please."),
        asks(tool_call("accept_offer"), tool_call("end_conversation", outcome="OFFER_ACCEPTED")),
        say("It is yours."),
    )
    assert waiting.outcome is Outcome.OFFER_ACCEPTED

    # 3. A new patient insists on a late slot and accepts the clinic's warning.
    second = world.start(world.demo_appointment(SlotType.NEW_CONSULT))
    late = world.open_slot(SlotType.NEW_CONSULT, NEXT_DAY, 15, 40)
    turn(runner.open(second.id), say("Hello, this is the clinic. Please fill in the form below."))
    turn(
        runner.on_identity_submitted(second.id, world.dob(second.patient_id)),
        say("Thank you. Does the time suit you?"),
    )
    turn(
        runner.on_patient_message(second.id, "Can I come at 15:40 the day after?"),
        asks(tool_call("find_alternatives", requested_start=late.start.isoformat())),
        asks(tool_call("hold_slot", slot_id=late.id)),  # refused: the patient has not seen it
        asks(tool_call("request_acknowledgement", slot_id=late.id, warning="LATE_NEW_PATIENT")),
        say("Please read the clinic's note about that time."),
    )
    turn(
        runner.on_acknowledgement(second.id, "book_anyway"),
        asks(tool_call("hold_slot", slot_id=late.id), tool_call("reschedule", slot_id=late.id)),
        say("Done. You are booked."),
    )
    assert world.core.appointments.get(second.appointment_id).late_new_patient is True

    # 4. Someone fails the identity check twice. The model is not asked after the second.
    stranger = world.start(world.appointment_at(SlotType.SPIROMETRY, 10))
    turn(runner.open(stranger.id), say("Hello, this is the clinic. Please fill in the form below."))
    turn(runner.on_identity_submitted(stranger.id, WRONG_DOB), say("That did not match."))
    turn(runner.on_identity_submitted(stranger.id, WRONG_DOB))
    turn(runner.on_patient_message(stranger.id, "Hello? What time is my test?"))
    assert stranger.status is ConversationStatus.CLOSED and stranger.outcome is Outcome.ESCALATED
    return flows


def test_nothing_sensitive_is_in_any_request_to_the_model(world: World, caplog):
    caplog.set_level(logging.DEBUG)
    flows = run_the_main_flows(world)
    requests = [request.text() for request in flows.model.requests]
    birthdays = set().union(*(dob_forms(p.date_of_birth) for p in world.data.patients))

    assert len(requests) == 25  # the flows really ran
    # The scan can see what the model is given: a booking time, a tool result, a tool definition.
    assert any('"start_label": "Wednesday 9 December at 09:00"' in text for text in requests)
    assert any('"alternatives"' in text for text in requests)
    assert all('"name": "escalate"' in text for text in requests)

    for name, outputs in [
        ("requests to the model", requests),
        ("messages to the patient", flows.sent),
        ("logs", [record.getMessage() for record in caplog.records]),
    ]:
        blob = "\n".join(outputs)
        assert MARKER not in blob, f"canary marker found in {name}"
        leaked = [form for form in birthdays if form in blob]
        assert not leaked, f"date of birth found in {name}: {leaked}"


def test_a_date_of_birth_typed_into_the_chat_is_removed_before_the_model_is_asked(world: World):
    flows = run_the_main_flows(world)
    typed = flows.model.requests[1]

    assert "It is me, born (date removed). Or (date removed)." in typed.said_by_others[-1]
    assert "looks like a date of birth. It was removed." in typed.said_by_others[-1]
    assert typed.tool_names == ["escalate"]


def test_the_clinics_preparation_text_never_passes_through_the_model(world: World):
    flows = run_the_main_flows(world)
    prep = world.core.texts.prep(SlotType.SPIROMETRY, "en")

    assert flows.sent.count(prep) == 1
    # Up to the end of the turn that sent it. After that it is part of the conversation so far.
    sending_turn_ends = 8
    assert all(prep not in r.text() for r in flows.model.requests[:sending_turn_ends])
    assert prep in flows.model.requests[sending_turn_ends].text()
