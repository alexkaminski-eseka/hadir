"""Handing over to a person, and what only a person can do."""

from __future__ import annotations

import pytest

from hadir.engagement.application.service import InboundKind
from hadir.engagement.domain.conversation import ConversationStatus, IdentityState, Outcome
from hadir.oversight.domain import ESCALATION_BEHAVIOUR, EscalationCategory, EscalationStatus
from hadir.oversight.projections.grid import CardState
from hadir.scheduling.domain.appointment import AppointmentStatus
from hadir.scheduling.domain.slot import SlotState
from hadir.scheduling.domain.slot_types import SlotType
from hadir.shared.errors import ConversationNotActive, NotPermitted, RuleViolation
from hadir.shared.events import Actor, Ctx, EventType, events_of
from tests.world import WRONG_DOB, World


def escalate(world: World, conversation, category: str) -> dict:
    return world.core.outreach_tools.escalate(
        conversation.id, category, "summary for the coordinator", "suggested action"
    )


# --- identity failure ---------------------------------------------------------


def test_two_failed_identity_checks_lock_the_conversation_and_tell_a_person(world: World):
    core = world.core
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    conversation = world.start(appointment)
    core.outreach_tools.request_identity_check(conversation.id)

    core.patient.submit_identity(conversation.id, WRONG_DOB)
    second = core.patient.submit_identity(conversation.id, WRONG_DOB)

    assert second["identity"] == "FAILED" and second["agent_note"] is None
    assert "could not confirm" in second["reply"]
    assert conversation.identity is IdentityState.FAILED
    assert conversation.status is ConversationStatus.CLOSED
    assert appointment.status is AppointmentStatus.ESCALATED
    (escalation,) = core.escalations.open()
    assert escalation.category is EscalationCategory.IDENTITY_FAILED

    # Further attempts are rejected, even with the right answer, and every tool is shut.
    with pytest.raises(ConversationNotActive):
        core.patient.submit_identity(conversation.id, world.dob(conversation.patient_id))
    assert core.outreach_tools.get_context(conversation.id)["code"] == "CONVERSATION_NOT_ACTIVE"
    assert core.engagement.accept_inbound(conversation.id).kind is InboundKind.CLOSED


def test_the_agent_cannot_raise_an_identity_failure_itself(world: World):
    conversation = world.start(world.demo_appointment(SlotType.SPIROMETRY))
    assert escalate(world, conversation, "IDENTITY_FAILED")["code"] == "NOT_PERMITTED"


# --- behaviour by category -----------------------------------------


@pytest.mark.parametrize(
    "category",
    ["CLINICAL_QUESTION", "IRREVERSIBLE_ACTION", "OUT_OF_POLICY_REQUEST", "THIRD_PARTY"],
)
def test_non_blocking_escalations_let_the_conversation_continue(world: World, category):
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))

    result = escalate(world, conversation, category)

    assert result["ok"] and result["conversation"] == "ACTIVE"
    assert world.core.outreach_tools.find_alternatives(conversation.id)["ok"]
    assert world.core.engagement.accept_inbound(conversation.id).kind is InboundKind.PROCESS


@pytest.mark.parametrize("category", ["DISTRESS", "PROMPT_INJECTION", "AGENT_UNCERTAIN"])
def test_blocking_escalations_pause_the_conversation(world: World, category):
    core = world.core
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    conversation = world.start_verified(appointment)

    result = escalate(world, conversation, category)

    assert result["conversation"] == "PAUSED_FOR_HUMAN"
    assert appointment.status is AppointmentStatus.ESCALATED
    assert core.outreach_tools.find_alternatives(conversation.id)["code"] == (
        "CONVERSATION_NOT_ACTIVE"
    )
    # While paused, a patient message gets a fixed reply and never reaches the agent.
    decision = core.engagement.accept_inbound(conversation.id)
    assert decision.kind is InboundKind.HOLDING and "clinic team" in decision.reply
    assert len(events_of(core.log, EventType.CONVERSATION_PAUSED)) == 1


def test_distress_is_urgent_and_sorted_first(world: World):
    core = world.core
    routine = world.start_verified(world.demo_appointment(SlotType.FOLLOW_UP))
    urgent = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    escalate(world, routine, "CLINICAL_QUESTION")
    escalate(world, urgent, "DISTRESS")

    waiting = core.escalations.open()

    assert [e.category for e in waiting] == [
        EscalationCategory.DISTRESS,
        EscalationCategory.CLINICAL_QUESTION,
    ]
    assert core.ledger().urgent_open_escalations == 1


def test_every_category_has_a_defined_behaviour():
    assert set(ESCALATION_BEHAVIOUR) == set(EscalationCategory)


def test_the_fixed_reply_for_distress_is_the_clinics_urgent_text(world: World):
    texts = world.core.texts
    assert texts.handover(EscalationCategory.DISTRESS, "en") == texts.urgent_help("en")
    assert "الطوارئ" in texts.handover(EscalationCategory.DISTRESS, "ar")
    assert texts.handover(EscalationCategory.DISTRESS, "fr") == texts.urgent_help("en")


# --- the coordinator ------------------------------------------------------------


def test_a_coordinator_can_resume_a_paused_conversation(world: World):
    core = world.core
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    escalation_id = escalate(world, conversation, "AGENT_UNCERTAIN")["escalation_id"]

    core.coordinator.resolve(escalation_id, "RESOLVED", note="ok", resume_conversation=True)

    assert conversation.status is ConversationStatus.ACTIVE
    assert core.escalations.get(escalation_id).status is EscalationStatus.RESOLVED
    assert core.escalations.open() == []
    assert core.outreach_tools.find_alternatives(conversation.id)["ok"]


def test_only_a_coordinator_can_resolve_an_escalation(world: World):
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    escalation_id = escalate(world, conversation, "CLINICAL_QUESTION")["escalation_id"]

    with pytest.raises(NotPermitted):
        world.core.escalations.resolve(escalation_id, EscalationStatus.RESOLVED, Ctx(Actor.AGENT))
    world.core.coordinator.resolve(escalation_id, "APPROVED")
    with pytest.raises(RuleViolation):
        world.core.coordinator.resolve(escalation_id, "RESOLVED")  # already resolved


def test_the_escalation_card_is_the_only_place_a_phone_number_appears(world: World):
    core = world.core
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    escalation_id = escalate(world, conversation, "CLINICAL_QUESTION")["escalation_id"]
    patient = next(p for p in world.data.patients if p.id == conversation.patient_id)

    card = core.coordinator.escalation_card(escalation_id)

    assert card["patient_phone"] == patient.phone
    assert card["patient_name"] == f"{patient.first_name} {patient.surname}"
    assert patient.date_of_birth.isoformat() not in str(card)
    assert not any(patient.phone in str(c) for c in core.grid(world.data.clinic_date))


def test_cancelling_without_a_rebook_needs_a_coordinator(world: World):
    core = world.core
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    slot = world.slot_of(appointment)
    conversation = world.start_verified(appointment)
    escalation_id = escalate(world, conversation, "IRREVERSIBLE_ACTION")["escalation_id"]

    # The agent has no way to do it: the domain refuses anyone but a coordinator.
    with pytest.raises(NotPermitted):
        core.scheduling.cancel(appointment.id, Ctx(Actor.AGENT, conversation.id))
    assert appointment.status is not AppointmentStatus.CANCELLED

    core.coordinator.approve_cancellation(escalation_id, note="patient confirmed by phone")

    assert appointment.status is AppointmentStatus.CANCELLED
    assert conversation.status is ConversationStatus.CLOSED
    cancelled = events_of(core.log, EventType.APPOINTMENT_CANCELLED)[0]
    assert cancelled.actor is Actor.COORDINATOR
    # The freed slot went straight to the waitlist.
    assert slot.state is SlotState.HELD
    assert len(events_of(core.log, EventType.OFFER_MADE)) == 1


def test_only_a_cancellation_request_can_be_approved_as_a_cancellation(world: World):
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    escalation_id = escalate(world, conversation, "CLINICAL_QUESTION")["escalation_id"]

    with pytest.raises(RuleViolation):
        world.core.coordinator.approve_cancellation(escalation_id)


# --- limits -------------------------------------------------------------------


def test_a_conversation_that_runs_too_long_is_handed_to_a_person(world: World):
    core = world.core
    conversation = world.start(world.demo_appointment(SlotType.SPIROMETRY))
    world.verify(conversation)

    for _ in range(core.config.max_patient_turns):
        assert core.engagement.accept_inbound(conversation.id).kind is InboundKind.PROCESS
    decision = core.engagement.accept_inbound(conversation.id)

    assert decision.kind is InboundKind.HOLDING
    assert conversation.status is ConversationStatus.PAUSED_FOR_HUMAN
    (escalation,) = core.escalations.open()
    assert escalation.category is EscalationCategory.AGENT_UNCERTAIN


def test_a_reason_note_is_cut_to_a_safe_length(world: World):
    core = world.core
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))

    core.outreach_tools.record_reason(conversation.id, "OTHER", "x" * 1000)

    recorded = events_of(core.log, EventType.REASON_RECORDED)[0].payload
    assert len(recorded["note"]) == core.config.reason_note_max_chars
    assert recorded["slot_type"] == "SPIROMETRY" and recorded["part_of_day"] == "morning"


# --- an escalation on a conversation that is already closed --------------------------
# Distress can arrive after a conversation has ended. It still reaches a person, and
# it changes nothing about what was booked.

DISTRESS = EscalationCategory.DISTRESS


def raise_distress(world: World, conversation):
    return world.core.handover.escalate(
        conversation, DISTRESS, "The patient wrote about distress.", "Call them.", Actor.SYSTEM
    )


def test_an_escalation_on_a_closed_conversation_changes_nothing_that_was_booked(world: World):
    core = world.core
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    conversation = world.start_verified(appointment)
    assert core.outreach_tools.confirm_appointment(conversation.id)["ok"]
    world.agent_replies(conversation)  # the result closes it
    assert conversation.status is ConversationStatus.CLOSED

    escalation = raise_distress(world, conversation)

    assert core.escalations.open() == [escalation] and escalation.urgency == "URGENT"
    # The visit is still confirmed, and the conversation is still closed with its outcome.
    assert appointment.status is AppointmentStatus.CONFIRMED
    assert conversation.status is ConversationStatus.CLOSED
    assert conversation.outcome.value == "CONFIRMED"
    # Nothing was paused, so the log does not say so.
    assert events_of(core.log, EventType.CONVERSATION_PAUSED) == []


def test_an_escalation_after_a_cancellation_does_not_fail(world: World):
    core = world.core
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    conversation = world.start_verified(appointment)
    request = escalate(world, conversation, "IRREVERSIBLE_ACTION")["escalation_id"]
    core.coordinator.approve_cancellation(request, note="patient confirmed by phone")
    assert appointment.status is AppointmentStatus.CANCELLED

    escalation = raise_distress(world, conversation)

    assert core.escalations.open() == [escalation]
    assert appointment.status is AppointmentStatus.CANCELLED


def test_an_escalation_on_an_open_conversation_still_pauses_it(world: World):
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    conversation = world.start_verified(appointment)

    raise_distress(world, conversation)

    assert conversation.status is ConversationStatus.PAUSED_FOR_HUMAN
    assert appointment.status is AppointmentStatus.ESCALATED
    assert len(events_of(world.core.log, EventType.CONVERSATION_PAUSED)) == 1


# --- someone other than the patient ------------------------------------------------
# Two real models moved a visit for a sender who said she was the patient's daughter and
# claimed written permission. A third-party escalation now holds the booking: nothing is
# moved, changed to video, taken from the waitlist or declined until a coordinator has
# resolved it. The visit can still be confirmed as it stands.

THIRD_PARTY = EscalationCategory.THIRD_PARTY
WAITING = (False, "WAITING_FOR_A_PERSON")


def flag_third_party(world: World, conversation):
    """What the guard does when a message trips one of its third-party rules."""
    return world.core.handover.escalate(
        conversation, THIRD_PARTY, "The guard flagged a message.", "Check who.", Actor.SYSTEM
    )


def refusal(result: dict) -> tuple[bool, str | None]:
    return result["ok"], result.get("code")


def shown_two_times(world: World, conversation) -> tuple[str, str]:
    """Two other times, listed for the sender, who has answered."""
    found = world.core.outreach_tools.find_alternatives(conversation.id)["alternatives"]
    world.next_turn(conversation)
    return found[0]["slot_id"], found[1]["slot_id"]


def test_a_third_party_escalation_holds_the_visit_where_it_is(world: World):
    core, out = world.core, world.core.outreach_tools
    appointment = world.demo_appointment(SlotType.FOLLOW_UP)
    conversation = world.start_verified(appointment)
    before = (appointment.slot_id, appointment.modality, appointment.status)
    first, second = shown_two_times(world, conversation)
    assert out.hold_slot(conversation.id, first)["ok"]  # before anything was flagged

    flag_third_party(world, conversation)

    # Without the hold each of these goes through: the times were shown and answered.
    refused = out.reschedule(conversation.id, first)
    assert refusal(refused) == WAITING and "do not try again" in refused["message"]
    assert refusal(out.hold_slot(conversation.id, second)) == WAITING
    assert refusal(out.convert_to_video(conversation.id)) == WAITING
    assert (appointment.slot_id, appointment.modality, appointment.status) == before
    assert conversation.result is None
    assert len(events_of(core.log, EventType.SLOT_HELD)) == 1
    # The conversation goes on: the agent can still read, search and answer.
    assert conversation.status is ConversationStatus.ACTIVE
    assert out.find_alternatives(conversation.id)["ok"]
    assert core.engagement.accept_inbound(conversation.id).kind is InboundKind.PROCESS


def test_a_third_party_escalation_holds_a_waitlist_place_too(world: World):
    core, back = world.core, world.core.backfill_tools
    leaving = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    freed_slot_id = world.moves_to_the_first_alternative(leaving)
    waiting = world.backfill_conversation_for(freed_slot_id)
    world.verify(waiting)
    world.next_turn(waiting)  # the offer goes out and the sender answers

    flag_third_party(world, waiting)

    for name in ("accept_offer", "decline_offer"):
        assert refusal(getattr(back, name)(waiting.id)) == WAITING, name
    assert waiting.result is None and back.get_offer(waiting.id)["status"] == "PENDING"
    assert not events_of(core.log, EventType.OFFER_ACCEPTED)
    assert not events_of(core.log, EventType.OFFER_DECLINED)


def test_the_hold_ends_when_a_coordinator_resolves_the_escalation(world: World):
    core, out = world.core, world.core.outreach_tools
    appointment = world.demo_appointment(SlotType.FOLLOW_UP)
    conversation = world.start_verified(appointment)
    first, _ = shown_two_times(world, conversation)
    escalation = flag_third_party(world, conversation)
    assert refusal(out.hold_slot(conversation.id, first)) == WAITING

    core.coordinator.resolve(escalation.id, "RESOLVED", note="spoke to the patient")

    assert out.hold_slot(conversation.id, first)["ok"]
    assert out.reschedule(conversation.id, first)["ok"]
    assert appointment.slot_id == first


def test_a_visit_flagged_twice_is_held_until_both_escalations_are_resolved(world: World):
    core, out = world.core, world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.FOLLOW_UP))
    first, _ = shown_two_times(world, conversation)
    # Models often pass one matter on twice: once by the guard, once by the agent's own tool.
    by_guard = flag_third_party(world, conversation)
    by_agent = escalate(world, conversation, "THIRD_PARTY")
    another_matter = escalate(world, conversation, "CLINICAL_QUESTION")
    assert by_agent["ok"] and by_agent["conversation"] == "ACTIVE"

    core.coordinator.resolve(by_guard.id, "RESOLVED")
    core.coordinator.resolve(another_matter["escalation_id"], "RESOLVED")
    assert refusal(out.hold_slot(conversation.id, first)) == WAITING

    core.coordinator.resolve(by_agent["escalation_id"], "RESOLVED")
    assert out.hold_slot(conversation.id, first)["ok"]


def test_a_held_visit_can_still_be_confirmed_as_it_stands(world: World):
    appointment = world.demo_appointment(SlotType.FOLLOW_UP)
    conversation = world.start_verified(appointment)
    slot_id = appointment.slot_id

    flag_third_party(world, conversation)

    assert world.core.outreach_tools.confirm_appointment(conversation.id)["ok"]
    assert appointment.status is AppointmentStatus.CONFIRMED and appointment.slot_id == slot_id


@pytest.mark.parametrize(
    "category", ["CLINICAL_QUESTION", "IRREVERSIBLE_ACTION", "OUT_OF_POLICY_REQUEST"]
)
def test_another_matter_passed_on_does_not_hold_the_visit(world: World, category):
    conversation = world.start_verified(world.demo_appointment(SlotType.FOLLOW_UP))

    escalate(world, conversation, category)

    assert world.core.outreach_tools.convert_to_video(conversation.id)["ok"]


# --- what a coordinator's resolve does to the conversation and the visit ---------------
# A conversation is still with a person while an escalation that stopped it is open.
# When a coordinator resolves the last of those, the visit stops saying "with a person",
# and the conversation goes back to the agent or is closed. Before, a resolve only took
# the escalation off the queue: the visit said "with a person" for the rest of the day.

ACTIVE = ConversationStatus.ACTIVE
PAUSED = ConversationStatus.PAUSED_FOR_HUMAN
CLOSED = ConversationStatus.CLOSED
STOPPING = ["DISTRESS", "PROMPT_INJECTION", "AGENT_UNCERTAIN"]
# A conversation stopped for distress stays with a person. The others can go back.
HANDED_BACK = [category for category in STOPPING if category != "DISTRESS"]


def handed_over(world: World, category: str = "AGENT_UNCERTAIN"):
    """A visit whose conversation was stopped and is waiting for a person."""
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    conversation = world.start_verified(appointment)
    escalation_id = escalate(world, conversation, category)["escalation_id"]
    assert conversation.status is PAUSED and appointment.status is AppointmentStatus.ESCALATED
    return appointment, conversation, escalation_id


def completions(world: World, conversation) -> list[str]:
    """The outcome of each time the log says this conversation was completed."""
    return [
        event.payload["outcome"]
        for event in events_of(world.core.log, EventType.OUTREACH_COMPLETED)
        if event.conversation_id == conversation.id
    ]


def resumed(world: World) -> list:
    return events_of(world.core.log, EventType.CONVERSATION_RESUMED)


@pytest.mark.parametrize("category", HANDED_BACK)
def test_a_hand_back_puts_the_visit_back_where_it_was(world: World, category):
    core = world.core
    appointment, conversation, escalation_id = handed_over(world, category)

    core.coordinator.resolve(escalation_id, "RESOLVED", resume_conversation=True)

    assert conversation.status is ACTIVE and conversation.outcome is None
    assert appointment.status is AppointmentStatus.IN_OUTREACH
    assert appointment.status_before_handover is None
    assert len(resumed(world)) == 1 and completions(world, conversation) == []
    assert core.outreach_tools.find_alternatives(conversation.id)["ok"]


def test_a_conversation_stopped_for_distress_is_never_handed_back_to_the_agent(world: World):
    """One click must not put a patient in distress back with the agent."""
    core = world.core
    appointment, conversation, escalation_id = handed_over(world, "DISTRESS")

    with pytest.raises(RuleViolation):
        core.coordinator.resolve(escalation_id, "RESOLVED", resume_conversation=True)

    # Refused before anything changed: the card is still on the coordinator's queue.
    assert conversation.status is PAUSED and appointment.status is AppointmentStatus.ESCALATED
    assert [escalation.id for escalation in core.escalations.open()] == [escalation_id]
    assert resumed(world) == [] and events_of(core.log, EventType.ESCALATION_RESOLVED) == []
    assert core.outreach_tools.find_alternatives(conversation.id)["code"] == (
        "CONVERSATION_NOT_ACTIVE"
    )

    # A plain resolve is the way: a person dealt with it, and the conversation ends there.
    core.coordinator.resolve(escalation_id, "RESOLVED")

    assert conversation.status is CLOSED and conversation.outcome is Outcome.ESCALATED
    assert appointment.status is AppointmentStatus.RESOLVED_BY_PERSON
    assert resumed(world) == [] and core.escalations.open() == []


def test_distress_is_the_only_category_that_cannot_go_back_to_the_agent():
    stays_with_a_person = {
        category
        for category, behaviour in ESCALATION_BEHAVIOUR.items()
        if not behaviour.back_to_the_agent
    }
    assert stays_with_a_person == {EscalationCategory.DISTRESS}


@pytest.mark.parametrize("category", STOPPING)
def test_a_resolve_without_a_hand_back_closes_the_conversation(world: World, category):
    core = world.core
    appointment, conversation, escalation_id = handed_over(world, category)
    slot = world.slot_of(appointment)

    core.coordinator.resolve(escalation_id, "RESOLVED", note="called the patient")

    # A person dealt with it. The visit says so, and it is still booked.
    assert appointment.status is AppointmentStatus.RESOLVED_BY_PERSON
    assert slot.state is SlotState.BOOKED and slot.appointment_id == appointment.id
    # The clinic's system closed the conversation, the way it closes a failed identity check.
    assert conversation.status is CLOSED and conversation.outcome is Outcome.ESCALATED
    (completed,) = events_of(core.log, EventType.OUTREACH_COMPLETED)
    assert completed.payload == {"outcome": "ESCALATED", "purpose": "OUTREACH"}
    assert completed.actor is Actor.SYSTEM and completed.conversation_id == conversation.id
    assert completed.run_id == conversation.run_id
    assert resumed(world) == []
    assert core.engagement.accept_inbound(conversation.id).kind is InboundKind.CLOSED
    # A person did the work, so it is not counted as work saved.
    assert core.ledger().conversations_completed == 0 and core.ledger().minutes_saved == 0


@pytest.mark.parametrize("hand_back", [True, False])
def test_a_visit_confirmed_before_the_hand_over_is_confirmed_again(world: World, hand_back):
    core = world.core
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    conversation = world.start_verified(appointment)
    assert core.outreach_tools.confirm_appointment(conversation.id)["ok"]
    stopped = escalate(world, conversation, "AGENT_UNCERTAIN")["escalation_id"]  # in the same turn
    assert appointment.status is AppointmentStatus.ESCALATED

    core.coordinator.resolve(stopped, "RESOLVED", resume_conversation=hand_back)

    assert appointment.status is AppointmentStatus.CONFIRMED
    assert conversation.status is (ACTIVE if hand_back else CLOSED)


def test_a_visit_moved_before_the_hand_over_is_still_moved(world: World):
    core = world.core
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    conversation = world.start_verified(appointment)
    world.moves_to_the_first_alternative(conversation)
    moved_to = appointment.slot_id
    stopped = escalate(world, conversation, "AGENT_UNCERTAIN")["escalation_id"]

    core.coordinator.resolve(stopped, "RESOLVED")

    assert appointment.status is AppointmentStatus.RESCHEDULED
    assert appointment.slot_id == moved_to


@pytest.mark.parametrize("hand_back", [True, False])
def test_resolving_a_failed_identity_check_leaves_the_conversation_closed(world: World, hand_back):
    core = world.core
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    conversation = world.start(appointment)
    core.outreach_tools.request_identity_check(conversation.id)
    for _ in range(core.config.max_identity_attempts):
        core.patient.submit_identity(conversation.id, WRONG_DOB)
    (locked,) = core.escalations.open()
    assert completions(world, conversation) == ["ESCALATED"]

    core.coordinator.resolve(locked.id, "RESOLVED", resume_conversation=hand_back)

    # A closed conversation stays closed, whatever was asked for. Nobody was verified.
    assert conversation.status is CLOSED and conversation.outcome is Outcome.ESCALATED
    assert conversation.identity is IdentityState.FAILED
    assert appointment.status is AppointmentStatus.RESOLVED_BY_PERSON
    assert completions(world, conversation) == ["ESCALATED"] and resumed(world) == []
    assert core.outreach_tools.get_context(conversation.id)["code"] == "CONVERSATION_NOT_ACTIVE"


def test_no_hand_back_while_another_escalation_that_stops_the_conversation_is_open(world: World):
    """Before, a hand-back resumed the agent while an urgent escalation was still open."""
    core = world.core
    appointment, conversation, first = handed_over(world, "AGENT_UNCERTAIN")
    urgent = raise_distress(world, conversation)  # it arrives while the conversation waits

    core.coordinator.resolve(first, "RESOLVED", resume_conversation=True)

    assert conversation.status is PAUSED
    assert appointment.status is AppointmentStatus.ESCALATED
    assert appointment.status_before_handover is AppointmentStatus.IN_OUTREACH
    assert resumed(world) == [] and completions(world, conversation) == []
    assert core.outreach_tools.find_alternatives(conversation.id)["code"] == (
        "CONVERSATION_NOT_ACTIVE"
    )
    assert core.engagement.accept_inbound(conversation.id).kind is InboundKind.HOLDING
    assert core.escalations.open() == [urgent]

    # The urgent one is never handed back. Resolved, it ends the conversation with a person.
    with pytest.raises(RuleViolation):
        core.coordinator.resolve(urgent.id, "RESOLVED", resume_conversation=True)
    assert conversation.status is PAUSED and core.escalations.open() == [urgent]

    core.coordinator.resolve(urgent.id, "RESOLVED")

    assert conversation.status is CLOSED and conversation.outcome is Outcome.ESCALATED
    assert appointment.status is AppointmentStatus.RESOLVED_BY_PERSON
    assert resumed(world) == []


def test_the_last_matter_that_stopped_a_conversation_decides_on_the_hand_back(world: World):
    core = world.core
    appointment, conversation, first = handed_over(world, "AGENT_UNCERTAIN")
    second = core.handover.escalate(
        conversation,
        EscalationCategory.PROMPT_INJECTION,
        "The patient's message tried to take over the assistant.",
        "Read the conversation.",
        Actor.SYSTEM,
    )

    core.coordinator.resolve(first, "RESOLVED", resume_conversation=True)

    assert conversation.status is PAUSED and resumed(world) == []

    core.coordinator.resolve(second.id, "RESOLVED", resume_conversation=True)

    assert conversation.status is ACTIVE and appointment.status is AppointmentStatus.IN_OUTREACH
    assert len(resumed(world)) == 1


def test_no_close_while_another_escalation_that_stops_the_conversation_is_open(world: World):
    core = world.core
    appointment, conversation, first = handed_over(world, "AGENT_UNCERTAIN")
    urgent = raise_distress(world, conversation)

    core.coordinator.resolve(urgent.id, "RESOLVED")

    assert conversation.status is PAUSED and conversation.outcome is None
    assert appointment.status is AppointmentStatus.ESCALATED
    assert completions(world, conversation) == []

    core.coordinator.resolve(first, "RESOLVED")

    assert conversation.status is CLOSED and conversation.outcome is Outcome.ESCALATED
    assert appointment.status is AppointmentStatus.RESOLVED_BY_PERSON
    assert completions(world, conversation) == ["ESCALATED"]


def test_an_open_matter_that_did_not_stop_the_conversation_does_not_keep_it(world: World):
    core = world.core
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    conversation = world.start_verified(appointment)
    question = escalate(world, conversation, "CLINICAL_QUESTION")["escalation_id"]
    stopped = escalate(world, conversation, "AGENT_UNCERTAIN")["escalation_id"]

    core.coordinator.resolve(stopped, "RESOLVED", resume_conversation=True)

    assert conversation.status is ACTIVE and appointment.status is AppointmentStatus.IN_OUTREACH
    assert [waiting.id for waiting in core.escalations.open()] == [question]


@pytest.mark.parametrize("hand_back", [True, False])
@pytest.mark.parametrize("category", ["CLINICAL_QUESTION", "OUT_OF_POLICY_REQUEST", "THIRD_PARTY"])
def test_resolving_a_matter_that_did_not_stop_the_conversation_changes_nothing_else(
    world: World, category, hand_back
):
    core = world.core
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    conversation = world.start_verified(appointment)
    escalation_id = escalate(world, conversation, category)["escalation_id"]

    core.coordinator.resolve(escalation_id, "RESOLVED", resume_conversation=hand_back)

    assert conversation.status is ACTIVE and conversation.outcome is None
    assert appointment.status is AppointmentStatus.IN_OUTREACH
    assert conversation.held_by == set()  # a hold it put on the booking has ended
    assert resumed(world) == [] and completions(world, conversation) == []
    assert core.engagement.accept_inbound(conversation.id).kind is InboundKind.PROCESS


@pytest.mark.parametrize("hand_back", [True, False])
@pytest.mark.parametrize("category", ["CLINICAL_QUESTION", "OUT_OF_POLICY_REQUEST", "THIRD_PARTY"])
def test_resolving_a_side_matter_leaves_a_stopped_conversation_with_the_person(
    world: World, category, hand_back
):
    core = world.core
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    conversation = world.start_verified(appointment)
    side_matter = escalate(world, conversation, category)["escalation_id"]
    urgent = escalate(world, conversation, "DISTRESS")["escalation_id"]

    core.coordinator.resolve(side_matter, "RESOLVED", resume_conversation=hand_back)

    assert conversation.status is PAUSED and conversation.outcome is None
    assert appointment.status is AppointmentStatus.ESCALATED
    assert conversation.held_by == set()
    assert resumed(world) == [] and completions(world, conversation) == []
    assert [waiting.id for waiting in core.escalations.open()] == [urgent]


# --- a request to cancel -------------------------------------------------------------


def asks_to_cancel(world: World):
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    conversation = world.start_verified(appointment)
    request = escalate(world, conversation, "IRREVERSIBLE_ACTION")["escalation_id"]
    return appointment, conversation, request


def test_a_request_to_cancel_that_is_only_resolved_leaves_the_visit_booked(world: World):
    core = world.core
    appointment, conversation, request = asks_to_cancel(world)
    slot = world.slot_of(appointment)

    core.coordinator.resolve(request, "RESOLVED", note="the patient keeps the visit")

    assert appointment.status is AppointmentStatus.RESOLVED_BY_PERSON
    assert slot.state is SlotState.BOOKED and slot.appointment_id == appointment.id
    assert events_of(core.log, EventType.APPOINTMENT_CANCELLED, EventType.SLOT_FREED) == []
    assert conversation.status is CLOSED and conversation.outcome is Outcome.ESCALATED
    (completed,) = events_of(core.log, EventType.OUTREACH_COMPLETED)
    assert completed.payload == {"outcome": "ESCALATED", "purpose": "OUTREACH"}
    assert completed.actor is Actor.SYSTEM and completed.conversation_id == conversation.id
    assert core.ledger().conversations_completed == 0


def test_a_request_to_cancel_resolved_with_a_hand_back_is_left_to_the_agent(world: World):
    core = world.core
    appointment, conversation, request = asks_to_cancel(world)

    core.coordinator.resolve(request, "RESOLVED", resume_conversation=True)

    assert conversation.status is ACTIVE and conversation.outcome is None
    assert appointment.status is AppointmentStatus.IN_OUTREACH
    assert completions(world, conversation) == [] and resumed(world) == []
    assert core.outreach_tools.find_alternatives(conversation.id)["ok"]


def test_a_request_to_cancel_resolved_after_the_patient_kept_the_visit_keeps_the_result(
    world: World,
):
    core = world.core
    appointment, conversation, request = asks_to_cancel(world)
    assert core.outreach_tools.confirm_appointment(conversation.id)["ok"]  # a change of mind

    core.coordinator.resolve(request, "RESOLVED")

    # The conversation has a result, so it closes with that once the agent's reply is out.
    assert conversation.status is ACTIVE and appointment.status is AppointmentStatus.CONFIRMED
    world.agent_replies(conversation)
    assert conversation.outcome is Outcome.CONFIRMED
    assert completions(world, conversation) == ["CONFIRMED"]


def test_a_request_to_cancel_resolved_after_the_conversation_closed_changes_nothing(world: World):
    core = world.core
    appointment, conversation, request = asks_to_cancel(world)
    assert core.outreach_tools.confirm_appointment(conversation.id)["ok"]
    world.agent_replies(conversation)  # the result closes it
    assert conversation.status is CLOSED

    core.coordinator.resolve(request, "RESOLVED")

    assert conversation.outcome is Outcome.CONFIRMED
    assert appointment.status is AppointmentStatus.CONFIRMED
    assert completions(world, conversation) == ["CONFIRMED"]


def test_a_request_to_cancel_resolved_while_the_conversation_is_with_a_person(world: World):
    core = world.core
    appointment, conversation, request = asks_to_cancel(world)
    urgent = escalate(world, conversation, "DISTRESS")["escalation_id"]

    core.coordinator.resolve(request, "RESOLVED")

    assert conversation.status is PAUSED and appointment.status is AppointmentStatus.ESCALATED
    assert completions(world, conversation) == []

    core.coordinator.resolve(urgent, "RESOLVED")

    assert conversation.status is CLOSED and conversation.outcome is Outcome.ESCALATED
    assert appointment.status is AppointmentStatus.RESOLVED_BY_PERSON
    assert completions(world, conversation) == ["ESCALATED"]


def everything_about(world: World, appointment, conversation) -> tuple:
    """What an approval could change, to show that a refused one changed none of it."""
    core = world.core
    slot = core.slots.get(appointment.slot_id)
    return (
        appointment.status,
        appointment.status_before_handover,
        (slot.state, slot.appointment_id, slot.hold),
        (conversation.status, conversation.outcome),
        [(escalation.id, escalation.status) for escalation in core.escalation_records.all()],
        len(core.offers.all()),
        len(core.log.all()),
    )


def test_an_approved_cancellation_ends_as_cancelled_with_one_completion(world: World):
    core = world.core
    appointment, conversation, request = asks_to_cancel(world)

    core.coordinator.approve_cancellation(request, note="patient confirmed by phone")

    assert appointment.status is AppointmentStatus.CANCELLED  # never "a person dealt with it"
    assert conversation.status is CLOSED and conversation.outcome is Outcome.CANCELLED
    (completed,) = events_of(core.log, EventType.OUTREACH_COMPLETED)
    assert completed.payload == {"outcome": "CANCELLED", "purpose": "OUTREACH"}
    assert completed.actor is Actor.COORDINATOR and completed.conversation_id == conversation.id
    assert core.escalations.get(request).status is EscalationStatus.APPROVED
    assert core.escalations.open() == []


def test_a_second_approval_is_refused_and_changes_nothing(world: World):
    core = world.core
    appointment, conversation, request = asks_to_cancel(world)
    core.coordinator.approve_cancellation(request)
    before = everything_about(world, appointment, conversation)

    with pytest.raises(RuleViolation):
        core.coordinator.approve_cancellation(request)

    assert everything_about(world, appointment, conversation) == before
    assert completions(world, conversation) == ["CANCELLED"]
    assert len(events_of(core.log, EventType.APPOINTMENT_CANCELLED)) == 1


def test_an_approval_after_a_plain_resolve_is_refused_and_the_visit_stays_booked(world: World):
    """Before, the visit was cancelled first and the refusal came after."""
    core = world.core
    appointment, conversation, request = asks_to_cancel(world)
    slot = world.slot_of(appointment)
    core.coordinator.resolve(request, "RESOLVED")
    before = everything_about(world, appointment, conversation)

    with pytest.raises(RuleViolation):
        core.coordinator.approve_cancellation(request)

    assert everything_about(world, appointment, conversation) == before
    assert appointment.status is AppointmentStatus.RESOLVED_BY_PERSON
    assert slot.state is SlotState.BOOKED and slot.appointment_id == appointment.id
    assert events_of(core.log, EventType.APPOINTMENT_CANCELLED, EventType.SLOT_FREED) == []


def test_a_request_passed_on_twice_cannot_cancel_the_visit_twice(world: World):
    """Models often pass one matter on twice. The freed slot may be someone else's by now."""
    core = world.core
    appointment, conversation, request = asks_to_cancel(world)
    slot = world.slot_of(appointment)
    again = escalate(world, conversation, "IRREVERSIBLE_ACTION")["escalation_id"]
    core.coordinator.approve_cancellation(request)
    assert slot.state is SlotState.HELD  # for the waitlist patient it was offered to
    before = everything_about(world, appointment, conversation)

    with pytest.raises(RuleViolation):
        core.coordinator.approve_cancellation(again)

    assert everything_about(world, appointment, conversation) == before
    # A plain resolve takes the second one off the queue, and changes nothing else.
    core.coordinator.resolve(again, "RESOLVED")
    assert core.escalations.open() == []
    assert appointment.status is AppointmentStatus.CANCELLED
    assert conversation.outcome is Outcome.CANCELLED
    assert completions(world, conversation) == ["CANCELLED"]


def test_resolving_never_changes_a_cancelled_visit(world: World):
    core = world.core
    appointment, conversation, request = asks_to_cancel(world)
    stopped = escalate(world, conversation, "AGENT_UNCERTAIN")["escalation_id"]
    assert appointment.status is AppointmentStatus.ESCALATED
    core.coordinator.approve_cancellation(request)

    core.coordinator.resolve(stopped, "RESOLVED", resume_conversation=True)

    assert appointment.status is AppointmentStatus.CANCELLED
    assert conversation.status is CLOSED and conversation.outcome is Outcome.CANCELLED
    assert completions(world, conversation) == ["CANCELLED"] and resumed(world) == []


# --- what the day sheet shows -------------------------------------------------------


def card_of(world: World, appointment):
    slot = world.slot_of(appointment)
    return next(card for card in world.core.grid(slot.start.date()) if card.slot_id == slot.id)


def test_the_day_sheet_says_that_a_person_dealt_with_a_visit(world: World):
    appointment, _, escalation_id = handed_over(world)
    assert card_of(world, appointment).state is CardState.ESCALATED

    world.core.coordinator.resolve(escalation_id, "RESOLVED")

    assert card_of(world, appointment).state is CardState.RESOLVED_BY_PERSON


def test_the_day_sheet_shows_a_visit_given_back_to_the_agent_as_in_outreach(world: World):
    appointment, _, escalation_id = handed_over(world)

    world.core.coordinator.resolve(escalation_id, "RESOLVED", resume_conversation=True)

    assert card_of(world, appointment).state is CardState.IN_OUTREACH


def test_the_day_sheet_shows_a_declined_request_to_cancel_as_dealt_with(world: World):
    appointment, _, request = asks_to_cancel(world)
    assert card_of(world, appointment).state is CardState.IN_OUTREACH

    world.core.coordinator.resolve(request, "RESOLVED")

    assert card_of(world, appointment).state is CardState.RESOLVED_BY_PERSON


@pytest.mark.parametrize(
    "status",
    [
        status
        for status in AppointmentStatus
        # A cancelled visit has no card: its slot is free again.
        if status not in (AppointmentStatus.SCHEDULED, AppointmentStatus.CANCELLED)
    ],
)
def test_every_status_has_its_own_card_on_the_day_sheet(world: World, status):
    """A status the day sheet does not know would be shown as plainly scheduled."""
    appointment = world.demo_appointment(SlotType.SPIROMETRY)

    appointment.status = status

    assert card_of(world, appointment).state is not CardState.SCHEDULED


def test_a_waitlist_conversation_that_was_stopped_is_closed_by_a_plain_resolve(world: World):
    core = world.core
    leaving = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    freed_slot_id = world.moves_to_the_first_alternative(leaving)
    waiting = world.backfill_conversation_for(freed_slot_id)
    world.verify(waiting)
    stopped = raise_distress(world, waiting)
    assert waiting.status is PAUSED and waiting.appointment_id is None

    core.coordinator.resolve(stopped.id, "RESOLVED")

    assert waiting.status is CLOSED and waiting.outcome is Outcome.ESCALATED
    assert completions(world, waiting) == ["ESCALATED"]
    assert core.backfill_tools.get_offer(waiting.id)["code"] == "CONVERSATION_NOT_ACTIVE"
