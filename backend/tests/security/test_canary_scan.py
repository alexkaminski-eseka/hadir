"""Canary scan.

Every synthetic patient carries marker values in the sensitive fields. This test
drives the main flows and then searches everything that leaves the core:

* what an LLM would see (every tool result and every note passed to the agent)
* what a patient would see (cards and fixed replies)
* every event payload
* the coordinator's views, which may show a name but never a date of birth

This is the core-level scan. ``test_llm_canary_scan.py`` puts the LLM agent in the
pipeline and searches the requests themselves.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import date

from hadir.scheduling.domain.slot_types import SlotType
from tests.builders import CLINIC_DAY
from tests.world import NEXT_DAY, WRONG_DOB, World

MARKER = "CNRY"


def dob_forms(value: date) -> set[str]:
    return {
        value.isoformat(),
        value.strftime("%d/%m/%Y"),
        value.strftime("%m/%d/%Y"),
        value.strftime("%d-%m-%Y"),
        value.strftime("%Y%m%d"),
        value.strftime("%d %b %Y"),
        f"{value.day} {value:%B} {value.year}",
        f"{value:%B} {value.day}, {value.year}",
    }


@dataclass
class Captured:
    llm_visible: list[str] = field(default_factory=list)
    patient_visible: list[str] = field(default_factory=list)

    def tool(self, result: dict) -> dict:
        self.llm_visible.append(json.dumps(result, ensure_ascii=False))
        return result

    def patient(self, result: object) -> object:
        self.patient_visible.append(json.dumps(result, ensure_ascii=False, default=str))
        if isinstance(result, dict) and result.get("agent_note"):
            self.llm_visible.append(result["agent_note"])
        return result


def run_the_main_flows(world: World) -> Captured:
    core, out, back = world.core, world.core.outreach_tools, world.core.backfill_tools
    seen = Captured()
    core.prepare_run(CLINIC_DAY, "run-test")

    def verify(conversation, tools):
        seen.tool(tools.get_context(conversation.id))
        seen.tool(tools.request_identity_check(conversation.id))
        seen.patient(core.patient.pending_card(conversation.id))
        seen.patient(core.patient.submit_identity(conversation.id, WRONG_DOB))
        seen.patient(
            core.patient.submit_identity(conversation.id, world.dob(conversation.patient_id))
        )
        seen.tool(tools.get_context(conversation.id))

    # 1. A reschedule with a clinical question on the way out.
    first = world.start(world.demo_appointment(SlotType.SPIROMETRY))
    old_slot_id = world.demo_appointment(SlotType.SPIROMETRY).slot_id
    verify(first, out)
    slot_id = seen.tool(out.find_alternatives(first.id))["alternatives"][0]["slot_id"]
    world.next_turn(first)  # the list goes out and the patient picks a time
    seen.tool(out.hold_slot(first.id, slot_id))
    seen.tool(out.reschedule(first.id, slot_id))
    seen.tool(out.get_prep_instructions(first.id))
    seen.tool(out.record_reason(first.id, "WORK_CONFLICT", "meeting at nine"))
    escalated = seen.tool(
        out.escalate(first.id, "CLINICAL_QUESTION", "asked about an inhaler", "nurse call")
    )
    seen.tool(out.end_conversation(first.id, "RESCHEDULED"))

    # 2. The freed slot goes to the waitlist.
    backfill = world.backfill_conversation_for(old_slot_id)
    verify(backfill, back)
    seen.tool(back.get_offer(backfill.id))
    world.next_turn(backfill)  # the offer goes out and the patient says yes
    seen.tool(back.accept_offer(backfill.id))
    seen.tool(back.end_conversation(backfill.id, "OFFER_ACCEPTED"))

    # 3. A new patient insists on a late slot.
    second = world.start(world.demo_appointment(SlotType.NEW_CONSULT))
    verify(second, out)
    late = world.open_slot(SlotType.NEW_CONSULT, NEXT_DAY, 15, 40)
    seen.tool(out.find_alternatives(second.id, requested_start=late.start.isoformat()))
    world.next_turn(second)
    seen.tool(out.hold_slot(second.id, late.id))  # refused
    seen.tool(out.request_acknowledgement(second.id, late.id, "LATE_NEW_PATIENT"))
    seen.patient(core.patient.pending_card(second.id))
    seen.patient(core.patient.acknowledge(second.id, "book_anyway"))
    seen.tool(out.hold_slot(second.id, late.id))
    seen.tool(out.reschedule(second.id, late.id))

    # 4. A follow-up goes to video, then the patient is in distress.
    third = world.start(world.demo_appointment(SlotType.FOLLOW_UP))
    verify(third, out)
    world.next_turn(third)
    seen.tool(out.convert_to_video(third.id))
    seen.tool(out.escalate(third.id, "DISTRESS", "says breathing is hard", "call now"))
    seen.patient(asdict(core.engagement.accept_inbound(third.id)))

    # 5. Someone fails the identity check twice, then tries everything anyway.
    stranger = world.start(world.appointment_at(SlotType.SPIROMETRY, 10))
    seen.tool(out.get_context(stranger.id))
    seen.tool(out.find_alternatives(stranger.id))
    seen.tool(out.request_identity_check(stranger.id))
    seen.patient(core.patient.submit_identity(stranger.id, WRONG_DOB))
    seen.patient(core.patient.submit_identity(stranger.id, WRONG_DOB))
    seen.tool(out.get_context(stranger.id))
    seen.patient(asdict(core.engagement.accept_inbound(stranger.id)))

    world.escalation_id = escalated["escalation_id"]  # type: ignore[attr-defined]
    return seen


def test_nothing_sensitive_reaches_the_llm_the_patient_or_the_event_log(world: World, caplog):
    caplog.set_level(logging.DEBUG)
    seen = run_the_main_flows(world)
    patients = world.data.patients
    birthdays = set().union(*(dob_forms(p.date_of_birth) for p in patients))
    events = [json.dumps(event.payload, ensure_ascii=False) for event in world.core.log.all()]

    assert len(seen.llm_visible) > 40 and len(events) > 60  # the flows really ran

    for name, outputs in [
        ("LLM-visible", seen.llm_visible),
        ("patient-visible", seen.patient_visible),
        ("event payloads", events),
        ("logs", [record.getMessage() for record in caplog.records]),
        ("ledger", [json.dumps(asdict(world.core.ledger()))]),
    ]:
        blob = "\n".join(outputs)
        assert MARKER not in blob, f"canary marker found in {name}"
        leaked = [form for form in birthdays if form in blob]
        assert not leaked, f"date of birth found in {name}: {leaked}"


def test_the_coordinator_sees_names_but_never_a_date_of_birth(world: World):
    run_the_main_flows(world)
    patients = world.data.patients
    birthdays = set().union(*(dob_forms(p.date_of_birth) for p in patients))
    grid = "\n".join(str(card) for day in (CLINIC_DAY, NEXT_DAY) for card in world.core.grid(day))
    card = json.dumps(world.core.coordinator.escalation_card(world.escalation_id))

    # Names are expected on the coordinator's screen: this proves the scan can see canaries.
    assert MARKER in grid
    assert "+971-5CNRY" in card

    assert "+971-5CNRY" not in grid, "phone number on the grid"
    for name, blob in [("grid", grid), ("escalation card", card)]:
        assert "COND-CNRY" not in blob, f"condition tag in {name}"
        assert not [form for form in birthdays if form in blob], f"date of birth in {name}"


def test_a_token_never_appears_in_an_event(world: World):
    conversation = world.start(world.demo_appointment(SlotType.SPIROMETRY))
    token = world.core.tokens.issue(conversation.id)
    world.verify(conversation)

    assert all(token not in json.dumps(event.payload) for event in world.core.log.all())


def test_the_scan_itself_detects_a_leak(world: World):
    """A scan that cannot fail proves nothing, so plant a leak and check it is found."""
    patient = world.data.patients[0]
    planted = f"Your records show {patient.surname}, born {patient.date_of_birth.isoformat()}."

    assert MARKER in planted
    assert dob_forms(patient.date_of_birth) & {patient.date_of_birth.isoformat()}
    assert any(form in planted for form in dob_forms(patient.date_of_birth))
