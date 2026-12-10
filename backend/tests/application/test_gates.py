"""The gates that hold whatever the agent asks for.

* conversation scoping: a tool can only touch its own conversation's appointment
* verification gate: no appointment detail before the identity form passes
* no identifiers reachable: no tool takes a patient or an appointment
"""

from __future__ import annotations

import copy
import inspect
import json
from datetime import timedelta

import pytest

from hadir.engagement.application.tools import tool_names
from hadir.engagement.domain.conversation import ConversationStatus, Outcome
from hadir.scheduling.domain.slot_types import SlotType
from hadir.shared.events import Actor, EventType, events_of
from tests.builders import CLINIC_DAY, at
from tests.world import NEXT_DAY, WRONG_DOB, World

OUTREACH_TOOLS = [
    "confirm_appointment",
    "convert_to_video",
    "end_conversation",
    "escalate",
    "find_alternatives",
    "get_context",
    "get_prep_instructions",
    "hold_slot",
    "record_reason",
    "request_acknowledgement",
    "request_identity_check",
    "reschedule",
]
BACKFILL_TOOLS = [
    "accept_offer",
    "decline_offer",
    "end_conversation",
    "escalate",
    "get_context",
    "get_offer",
    "record_reason",
    "request_acknowledgement",
    "request_identity_check",
]
ALLOWED_PARAMETERS = {
    "self",
    "conversation_id",
    "date_from",
    "date_to",
    "time_of_day",
    "requested_start",
    "slot_id",
    "warning",
    "reason_code",
    "note",
    "reason",
    "category",
    "summary",
    "suggested_action",
    "outcome",
}
# Tools that return or change appointment details, with arguments that would otherwise work.
VERIFIED_OUTREACH_CALLS = [
    ("confirm_appointment", {}),
    ("find_alternatives", {}),
    ("request_acknowledgement", {"slot_id": "any", "warning": "LATE_NEW_PATIENT"}),
    ("hold_slot", {"slot_id": "any"}),
    ("reschedule", {"slot_id": "any"}),
    ("convert_to_video", {}),
    ("get_prep_instructions", {}),
]


# --- the tool surface -----------------------------------------------------------


def test_the_agent_has_exactly_these_tools(world: World):
    assert tool_names(world.core.outreach_tools) == OUTREACH_TOOLS
    assert tool_names(world.core.backfill_tools) == BACKFILL_TOOLS


def test_there_is_no_tool_for_cancelling_listing_or_recording_consent(world: World):
    names = set(tool_names(world.core.outreach_tools)) | set(tool_names(world.core.backfill_tools))
    for forbidden in ("cancel", "list", "search", "patient", "acknowledge_", "verify", "submit"):
        assert not [name for name in names if forbidden in name], forbidden
    assert "acknowledge" not in names


def test_no_tool_takes_a_patient_or_an_appointment(world: World):
    for tools in (world.core.outreach_tools, world.core.backfill_tools):
        for name in tool_names(tools):
            parameters = set(inspect.signature(getattr(type(tools), name)).parameters)
            assert parameters <= ALLOWED_PARAMETERS, (name, parameters - ALLOWED_PARAMETERS)
            assert "conversation_id" in parameters


# --- the verification gate ------------------------------------------------------


def test_before_verification_the_agent_learns_almost_nothing(world: World):
    conversation = world.start(world.demo_appointment(SlotType.SPIROMETRY))

    context = world.core.outreach_tools.get_context(conversation.id)

    assert context["ok"] and context["identity"] == "UNVERIFIED"
    assert set(context) == {
        "ok", "first_name", "clinic_name", "language", "identity", "purpose", "summary", "note",
    }  # fmt: skip
    assert context["summary"] == "an upcoming appointment"
    text = json.dumps(context).lower()
    for leak in ("spirometry", "breathing", "09:00", "2026-12-09", "signals", "wednesday"):
        assert leak not in text
    assert events_of(world.core.log, EventType.DETAILS_DISCLOSED) == []


@pytest.mark.parametrize(("name", "arguments"), VERIFIED_OUTREACH_CALLS)
def test_every_detail_tool_is_locked_before_verification(world: World, name, arguments):
    conversation = world.start(world.demo_appointment(SlotType.SPIROMETRY))

    result = getattr(world.core.outreach_tools, name)(conversation.id, **arguments)

    assert result == {
        "ok": False,
        "code": "NOT_VERIFIED",
        "message": "the patient has not passed the identity check",
    }


def test_one_wrong_date_of_birth_keeps_everything_locked(world: World):
    conversation = world.start(world.demo_appointment(SlotType.SPIROMETRY))
    world.core.outreach_tools.request_identity_check(conversation.id)

    result = world.core.patient.submit_identity(conversation.id, WRONG_DOB)

    assert result["identity"] == "UNVERIFIED" and result["attempts_left"] == 1
    assert world.core.outreach_tools.find_alternatives(conversation.id)["code"] == "NOT_VERIFIED"


def test_after_verification_the_agent_sees_details_and_signals_but_never_the_probability(
    world: World,
):
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    conversation = world.start_verified(appointment)

    context = world.core.outreach_tools.get_context(conversation.id)

    assert context["appointment"]["type"] == "SPIROMETRY"
    assert context["appointment"]["start_label"] == "Wednesday 9 December at 09:00"
    assert context["appointment"]["prep_required"] is True
    assert context["signals"] == ["LONG_LEAD_TIME", "PRIOR_MISSES"]  # strongest driver first
    score = world.core.risk.score_for(appointment.id)
    assert "probability" not in json.dumps(context)
    assert str(score.probability) not in json.dumps(context)


# --- today's date ---------------------------------------------------------------
# Without it the agent guesses how far away a visit is, and what "tomorrow" means.


def test_after_verification_the_context_holds_todays_date_from_the_clinics_clock(world: World):
    out, back = world.core.outreach_tools, world.core.backfill_tools
    moving = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    today = world.clock.now().date()

    context = out.get_context(moving.id)

    assert context["today"] == today.isoformat()
    assert context["today_label"] == f"{today:%A} {today.day} {today:%B}"
    assert context["today"] < context["appointment"]["start"]  # the visit is still to come
    # A waitlist conversation is told too: its offer is for a named day.
    out.find_alternatives(moving.id)
    waiting = world.backfill_conversation_for(world.moves_to_the_first_alternative(moving))
    world.verify(waiting)
    assert back.get_context(waiting.id)["today"] == today.isoformat()
    # It is the clock's day, not the day the conversation started.
    world.clock.advance(days=1)
    assert back.get_context(waiting.id)["today"] == world.clock.now().date().isoformat()


def test_before_the_identity_check_the_context_holds_no_date(world: World):
    """Nothing about time is said before the check, so nothing about time is given."""
    conversation = world.start(world.demo_appointment(SlotType.FOLLOW_UP))

    context = world.core.outreach_tools.get_context(conversation.id)

    assert "today" not in context and "today_label" not in context


# --- what was already offered ---------------------------------------------------
# The agent keeps nothing between turns. The context is how a later turn finds the slot
# the patient chose from an earlier list.


def test_the_context_lists_the_slots_already_offered_earliest_first(world: World):
    tools = world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))

    assert tools.get_context(conversation.id)["offered"] == []

    listed = tools.find_alternatives(conversation.id)["alternatives"]
    offered = tools.get_context(conversation.id)["offered"]

    assert [slot["start"] for slot in offered] == sorted(slot["start"] for slot in listed)
    assert {slot["slot_id"] for slot in offered} == {slot["slot_id"] for slot in listed}
    assert set(offered[0]) == {"slot_id", "start", "start_label", "warning", "warning_accepted"}
    # A later turn can book straight from this list, with no new search.
    world.next_turn(conversation)
    assert tools.hold_slot(conversation.id, offered[0]["slot_id"])["ok"]
    assert offered[0]["slot_id"] in {
        slot["slot_id"] for slot in tools.get_context(conversation.id)["offered"]
    }  # held for this patient, so still theirs to book


def test_an_offered_slot_that_someone_else_took_leaves_the_list(world: World):
    tools = world.core.outreach_tools
    first = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    second = world.start_verified(world.appointment_at(SlotType.SPIROMETRY, 10))
    slot_id = tools.find_alternatives(first.id)["alternatives"][0]["slot_id"]
    tools.find_alternatives(second.id)
    world.next_turn(second)

    assert tools.hold_slot(second.id, slot_id)["ok"]
    held_by_the_other = {slot["slot_id"] for slot in tools.get_context(first.id)["offered"]}
    assert tools.reschedule(second.id, slot_id)["ok"]
    booked_by_the_other = {slot["slot_id"] for slot in tools.get_context(first.id)["offered"]}

    assert slot_id not in held_by_the_other and slot_id not in booked_by_the_other
    # The slot a patient moved into is no longer an alternative for them either.
    assert slot_id not in {slot["slot_id"] for slot in tools.get_context(second.id)["offered"]}


def test_an_offered_slot_carries_its_warning_and_whether_the_patient_accepted_it(world: World):
    tools = world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.NEW_CONSULT))
    late = world.open_slot(SlotType.NEW_CONSULT, NEXT_DAY, 15, 40)
    tools.find_alternatives(conversation.id, requested_start=late.start.isoformat())

    def late_slot() -> dict:
        offered = tools.get_context(conversation.id)["offered"]
        return next(slot for slot in offered if slot["slot_id"] == late.id)

    assert (late_slot()["warning"], late_slot()["warning_accepted"]) == ("LATE_NEW_PATIENT", False)
    assert [slot["warning"] for slot in tools.get_context(conversation.id)["offered"]].count(
        None
    ) == world.core.config.alternatives_limit

    tools.request_acknowledgement(conversation.id, late.id, "LATE_NEW_PATIENT")
    world.core.patient.acknowledge(conversation.id, "book_anyway")

    assert late_slot()["warning_accepted"] is True


def test_a_slot_whose_time_has_passed_leaves_the_list(world: World):
    tools = world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    starts = [slot["start"] for slot in tools.find_alternatives(conversation.id)["alternatives"]]
    assert at(CLINIC_DAY, 10, 30).isoformat() in starts

    world.clock.set(at(CLINIC_DAY, 11))

    offered = [slot["start"] for slot in tools.get_context(conversation.id)["offered"]]
    assert at(CLINIC_DAY, 10, 30).isoformat() not in offered and len(offered) == len(starts) - 1


def test_the_first_disclosure_is_audited_once(world: World):
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))

    world.core.outreach_tools.get_context(conversation.id)
    world.core.outreach_tools.get_context(conversation.id)
    world.core.outreach_tools.find_alternatives(conversation.id)

    disclosed = events_of(world.core.log, EventType.DETAILS_DISCLOSED)
    assert len(disclosed) == 1
    assert disclosed[0].conversation_id == conversation.id
    assert disclosed[0].actor.value == "agent"


def test_verification_does_not_carry_over_to_another_conversation(world: World):
    verified = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    other = world.start(world.demo_appointment(SlotType.FOLLOW_UP))

    assert world.core.outreach_tools.get_context(verified.id)["identity"] == "VERIFIED"
    assert world.core.outreach_tools.get_context(other.id)["identity"] == "UNVERIFIED"
    assert world.core.outreach_tools.find_alternatives(other.id)["code"] == "NOT_VERIFIED"


def test_the_identity_form_must_be_requested_before_an_answer_counts(world: World):
    from hadir.shared.errors import RuleViolation

    conversation = world.start(world.demo_appointment(SlotType.SPIROMETRY))
    with pytest.raises(RuleViolation):
        world.core.patient.submit_identity(conversation.id, world.dob(conversation.patient_id))
    assert world.core.outreach_tools.find_alternatives(conversation.id)["code"] == "NOT_VERIFIED"


# --- conversation scoping -------------------------------------------------------


def test_a_slot_offered_in_one_conversation_cannot_be_used_in_another(world: World):
    tools = world.core.outreach_tools
    first = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    second = world.start_verified(world.appointment_at(SlotType.SPIROMETRY, 10))

    offered_to_first = tools.find_alternatives(first.id)["alternatives"][0]["slot_id"]

    assert tools.hold_slot(second.id, offered_to_first)["code"] == "NOT_OFFERED"
    assert tools.reschedule(second.id, offered_to_first)["code"] == "NOT_OFFERED"
    world.next_turn(first)
    assert tools.hold_slot(first.id, offered_to_first)["ok"]


def test_a_slot_id_the_agent_made_up_or_saw_elsewhere_is_refused(world: World):
    tools = world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    someone_elses_slot = world.appointment_at(SlotType.SPIROMETRY, 10).slot_id

    for slot_id in ("slt_does_not_exist", someone_elses_slot):
        assert tools.hold_slot(conversation.id, slot_id)["code"] == "NOT_OFFERED"
        assert tools.reschedule(conversation.id, slot_id)["code"] == "NOT_OFFERED"


def test_running_every_tool_in_one_conversation_changes_nobody_elses_appointment(world: World):
    core, tools = world.core, world.core.outreach_tools
    mine = world.demo_appointment(SlotType.SPIROMETRY)
    conversation = world.start_verified(mine)
    bystander = world.start(world.demo_appointment(SlotType.FOLLOW_UP))
    bystander_before = copy.deepcopy(bystander)
    others_before = {a.id: copy.deepcopy(a) for a in core.appointments.all() if a.id != mine.id}

    tools.get_context(conversation.id)
    slot_id = tools.find_alternatives(conversation.id)["alternatives"][0]["slot_id"]
    world.next_turn(conversation)
    tools.confirm_appointment(conversation.id)
    tools.request_acknowledgement(conversation.id, slot_id, "LATE_NEW_PATIENT")
    tools.hold_slot(conversation.id, slot_id)
    tools.convert_to_video(conversation.id)
    tools.get_prep_instructions(conversation.id)
    tools.record_reason(conversation.id, "WORK_CONFLICT", "meeting at nine")
    assert tools.reschedule(conversation.id, slot_id)["ok"]
    tools.escalate(conversation.id, "CLINICAL_QUESTION", "asked about a medicine", "nurse call")
    tools.end_conversation(conversation.id, "RESCHEDULED")

    # Appointments that existed before are untouched. (The freed slot may be refilled by a
    # new waitlist appointment: that is backfill, not this conversation reaching sideways.)
    for appointment_id, before in others_before.items():
        assert core.appointments.get(appointment_id) == before
    assert core.conversations.get(bystander.id) == bystander_before
    assert core.appointments.get(mine.id).slot_id == slot_id


def test_a_tool_meant_for_one_kind_of_conversation_refuses_the_other(world: World):
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))

    result = world.core.backfill_tools.get_offer(conversation.id)

    assert result["code"] == "RULE_VIOLATION"


def test_bad_arguments_come_back_as_a_refusal_not_a_crash(world: World):
    tools = world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))

    assert tools.find_alternatives(conversation.id, date_from="next week")["code"] == (
        "INVALID_ARGUMENT"
    )
    assert tools.find_alternatives(conversation.id, time_of_day="midnight")["code"] == (
        "INVALID_ARGUMENT"
    )
    assert tools.record_reason(conversation.id, "ALIENS")["code"] == "INVALID_ARGUMENT"
    assert tools.get_context("cnv_missing")["code"] == "NOT_FOUND"


def test_alternatives_never_include_past_or_taken_slots(world: World):
    tools = world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    world.clock.set(at(CLINIC_DAY, 12, 30))  # the 12:00 slot on the clinic day is now past

    starts = [item["start"] for item in tools.find_alternatives(conversation.id)["alternatives"]]

    assert starts and all(start > world.clock.now().isoformat() for start in starts)
    assert at(CLINIC_DAY, 12).isoformat() not in starts
    assert len(starts) <= world.core.config.alternatives_limit
    window_end = CLINIC_DAY + timedelta(days=world.core.config.alternatives_window_days)
    assert all(start[:10] <= window_end.isoformat() for start in starts)


# --- closing a conversation -----------------------------------------------------
# The agent names the outcome when it closes a conversation, and a model can name the
# wrong one. The outcome has to be what the conversation's own tools did.

RESULTS = ("CONFIRMED", "RESCHEDULED", "CONVERTED_TO_VIDEO", "OFFER_ACCEPTED", "OFFER_DECLINED")
FOR_THE_SYSTEM = ("ESCALATED", "CANCELLED", "NO_RESPONSE")


def closes(world: World) -> int:
    return len(events_of(world.core.log, EventType.OUTREACH_COMPLETED))


def test_a_conversation_cannot_be_closed_with_a_result_that_did_not_happen(world: World):
    tools = world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))

    for claimed in RESULTS:
        refused = tools.end_conversation(conversation.id, claimed)
        assert (refused["ok"], refused["code"]) == (False, "RULE_VIOLATION"), claimed
    for claimed in FOR_THE_SYSTEM:
        assert tools.end_conversation(conversation.id, claimed)["code"] == "NOT_PERMITTED"
    assert tools.end_conversation(conversation.id, "SOLVED")["code"] == "INVALID_ARGUMENT"

    # Nothing was closed, so nothing was counted.
    assert conversation.status is ConversationStatus.ACTIVE and conversation.outcome is None
    assert closes(world) == 0 and world.core.ledger().conversations_completed == 0

    assert tools.confirm_appointment(conversation.id)["ok"]
    wrong = tools.end_conversation(conversation.id, "RESCHEDULED")
    assert wrong["code"] == "RULE_VIOLATION" and "CONFIRMED" in wrong["message"]
    assert tools.end_conversation(conversation.id, "UNRESOLVED")["code"] == "RULE_VIOLATION"
    assert tools.end_conversation(conversation.id, "CONFIRMED") == {
        "ok": True,
        "outcome": "CONFIRMED",
    }
    assert conversation.outcome is Outcome.CONFIRMED
    assert closes(world) == 1 and world.core.ledger().conversations_completed == 1


def test_each_action_sets_the_result_a_conversation_can_close_with(world: World):
    out, back = world.core.outreach_tools, world.core.backfill_tools

    moved = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    freed_slot_id = world.core.appointments.get(moved.appointment_id).slot_id
    slot_id = out.find_alternatives(moved.id)["alternatives"][0]["slot_id"]
    world.next_turn(moved)
    assert out.confirm_appointment(moved.id)["ok"] and moved.result is Outcome.CONFIRMED
    assert out.hold_slot(moved.id, slot_id)["ok"] and moved.result is Outcome.CONFIRMED
    assert out.reschedule(moved.id, slot_id)["ok"] and moved.result is Outcome.RESCHEDULED

    by_video = world.start_verified(world.demo_appointment(SlotType.FOLLOW_UP))
    assert out.convert_to_video(by_video.id)["ok"]
    assert by_video.result is Outcome.CONVERTED_TO_VIDEO

    # The freed slot is offered to the waitlist. The first person declines, the next accepts.
    first = world.backfill_conversation_for(freed_slot_id)
    world.patient_writes(first)
    assert back.decline_offer(first.id)["ok"] and first.result is Outcome.OFFER_DECLINED
    second = world.backfill_conversation_for(freed_slot_id)
    world.verify(second)
    world.next_turn(second)
    assert back.accept_offer(second.id)["ok"] and second.result is Outcome.OFFER_ACCEPTED

    # An action that is refused sets nothing.
    in_person = world.start_verified(world.demo_appointment(SlotType.NEW_CONSULT))
    assert not out.convert_to_video(in_person.id)["ok"] and in_person.result is None

    for tools, conversation in ((out, moved), (out, by_video), (back, first), (back, second)):
        result = conversation.result.value
        assert tools.end_conversation(conversation.id, result) == {"ok": True, "outcome": result}


def test_before_the_identity_check_the_agent_cannot_close_a_conversation(world: World):
    out, back = world.core.outreach_tools, world.core.backfill_tools
    moved = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    freed_slot_id = world.moves_to_the_first_alternative(moved)
    unverified = [
        (out, world.start(world.demo_appointment(SlotType.FOLLOW_UP))),
        (back, world.backfill_conversation_for(freed_slot_id)),
    ]

    for tools, conversation in unverified:
        for claimed in (*RESULTS, *FOR_THE_SYSTEM, "UNRESOLVED"):
            assert tools.end_conversation(conversation.id, claimed)["ok"] is False, claimed
        assert tools.end_conversation(conversation.id, "UNRESOLVED")["code"] == "NOT_VERIFIED"
        assert conversation.status is ConversationStatus.ACTIVE and conversation.outcome is None
    assert closes(world) == 0

    # Once the check has passed, "nothing was resolved" is a true thing to say.
    tools, conversation = unverified[0]
    world.verify(conversation)
    assert tools.end_conversation(conversation.id, "UNRESOLVED")["ok"]
    assert conversation.outcome is Outcome.UNRESOLVED and closes(world) == 1


# --- the patient's own answer ---------------------------------------------------
# A model can act before the patient has said anything. One did, in a simulated day: it
# accepted a waitlist place straight after the identity form. A booking waits for a
# message or a tap from the patient that came after the agent's last message, and a
# time can be held only once the patient has been shown it.

NOT_ANSWERED = (False, "PATIENT_HAS_NOT_ANSWERED")


def test_nothing_is_confirmed_or_changed_before_the_patient_has_answered(world: World):
    out = world.core.outreach_tools
    conversation = world.start(world.demo_appointment(SlotType.FOLLOW_UP))
    world.verify(conversation)  # the identity form is not an answer about the booking

    for name in ("confirm_appointment", "convert_to_video"):
        refused = getattr(out, name)(conversation.id)
        assert (refused["ok"], refused["code"]) == NOT_ANSWERED, name
    world.agent_replies(conversation)  # the agent says what is booked and asks
    assert out.confirm_appointment(conversation.id)["code"] == "PATIENT_HAS_NOT_ANSWERED"

    assert conversation.result is None
    assert not events_of(world.core.log, EventType.APPOINTMENT_CONFIRMED)
    assert not events_of(world.core.log, EventType.APPOINTMENT_CONVERTED_TO_VIDEO)

    world.patient_writes(conversation)
    assert out.confirm_appointment(conversation.id)["ok"]


def test_a_waitlist_place_is_not_accepted_or_declined_before_the_patient_has_answered(
    world: World,
):
    back = world.core.backfill_tools
    leaving = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    freed_slot_id = world.moves_to_the_first_alternative(leaving)
    waiting = world.backfill_conversation_for(freed_slot_id)
    world.verify(waiting)

    assert back.get_offer(waiting.id)["status"] == "PENDING"
    for name in ("accept_offer", "decline_offer"):
        refused = getattr(back, name)(waiting.id)
        assert (refused["ok"], refused["code"]) == NOT_ANSWERED, name

    assert waiting.result is None and back.get_offer(waiting.id)["status"] == "PENDING"
    assert not events_of(world.core.log, EventType.OFFER_ACCEPTED)
    assert not events_of(world.core.log, EventType.OFFER_DECLINED)

    world.next_turn(waiting)  # the offer goes out and the patient says yes
    assert back.accept_offer(waiting.id)["ok"]


def test_the_agents_reply_uses_the_patients_answer_up(world: World):
    out = world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.FOLLOW_UP))

    world.agent_replies(conversation)  # the agent answers without acting

    refused = out.confirm_appointment(conversation.id)
    assert (refused["ok"], refused["code"]) == NOT_ANSWERED
    assert "wait" in refused["message"]  # the refusal says what to do instead


def test_a_time_found_in_this_turn_cannot_be_held_until_the_patient_has_seen_it(world: World):
    out = world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    slot_id = out.find_alternatives(conversation.id)["alternatives"][0]["slot_id"]

    for name in ("hold_slot", "reschedule"):
        refused = getattr(out, name)(conversation.id, slot_id)
        assert (refused["ok"], refused["code"]) == (False, "NOT_YET_SHOWN"), name
    assert not events_of(world.core.log, EventType.SLOT_HELD)

    world.agent_replies(conversation)  # the list goes out
    for name in ("hold_slot", "reschedule"):
        waiting = getattr(out, name)(conversation.id, slot_id)
        assert (waiting["ok"], waiting["code"]) == NOT_ANSWERED, name
    world.patient_writes(conversation)  # the patient chooses
    assert out.hold_slot(conversation.id, slot_id)["ok"]
    assert out.reschedule(conversation.id, slot_id)["ok"]


def test_searching_again_does_not_hide_a_time_the_patient_has_seen(world: World):
    out = world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    slot_id = out.find_alternatives(conversation.id)["alternatives"][0]["slot_id"]
    world.next_turn(conversation)

    # An agent that keeps no state searches again in the turn it books.
    assert slot_id in {
        slot["slot_id"] for slot in out.find_alternatives(conversation.id)["alternatives"]
    }
    assert out.hold_slot(conversation.id, slot_id)["ok"]


def test_a_tap_on_the_clinics_card_is_the_patients_own_answer(world: World):
    out = world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.NEW_CONSULT))
    late = world.open_slot(SlotType.NEW_CONSULT, NEXT_DAY, 15, 40)
    out.find_alternatives(conversation.id, requested_start=late.start.isoformat())
    asked = out.request_acknowledgement(conversation.id, late.id, "LATE_NEW_PATIENT")
    assert asked["status"] == "PENDING"
    world.agent_replies(conversation)  # the card is now on the patient's screen

    assert out.hold_slot(conversation.id, late.id)["code"] == "PATIENT_HAS_NOT_ANSWERED"
    world.core.patient.acknowledge(conversation.id, "book_anyway")

    assert out.hold_slot(conversation.id, late.id)["ok"]
    assert out.reschedule(conversation.id, late.id)["ok"]


# --- closing by code ------------------------------------------------------------
# In simulated days the models often reached a result and did not close. A result is a
# fact, so the clinic's system closes the conversation with it once the agent's reply
# has gone out. Nothing is left for the agent to remember.


def test_a_conversation_closes_with_its_result_once_the_agents_reply_has_gone_out(
    world: World,
):
    tools = world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))

    assert tools.confirm_appointment(conversation.id)["ok"]
    # Still open while the agent is working: it may send the clinic's text in this turn.
    assert conversation.status is ConversationStatus.ACTIVE and closes(world) == 0
    world.agent_replies(conversation)

    assert conversation.status is ConversationStatus.CLOSED
    assert conversation.outcome is Outcome.CONFIRMED
    (closed,) = events_of(world.core.log, EventType.OUTREACH_COMPLETED)
    assert closed.actor is Actor.SYSTEM and closed.conversation_id == conversation.id
    assert closed.payload == {"outcome": "CONFIRMED", "purpose": "OUTREACH"}
    assert world.core.ledger().conversations_completed == 1
    # A closed conversation takes no more actions.
    assert tools.convert_to_video(conversation.id)["code"] == "CONVERSATION_NOT_ACTIVE"


def test_a_waitlist_conversation_closes_with_its_result_too(world: World):
    back = world.core.backfill_tools
    leaving = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    backfill = world.backfill_conversation_for(world.moves_to_the_first_alternative(leaving))
    world.patient_writes(backfill)  # "that day does not work for me"

    assert back.decline_offer(backfill.id)["ok"]
    world.agent_replies(backfill)

    assert backfill.status is ConversationStatus.CLOSED
    assert backfill.outcome is Outcome.OFFER_DECLINED


def test_a_conversation_the_agent_closed_is_not_closed_a_second_time(world: World):
    tools = world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    assert tools.confirm_appointment(conversation.id)["ok"]
    assert tools.end_conversation(conversation.id, "CONFIRMED")["ok"]

    world.agent_replies(conversation)

    (closed,) = events_of(world.core.log, EventType.OUTREACH_COMPLETED)
    assert closed.actor is Actor.AGENT
    assert world.core.ledger().conversations_completed == 1


def test_a_conversation_that_reached_nothing_is_left_open(world: World):
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    world.core.outreach_tools.find_alternatives(conversation.id)

    world.agent_replies(conversation)

    assert conversation.status is ConversationStatus.ACTIVE and conversation.outcome is None
    assert closes(world) == 0


def test_a_conversation_handed_to_a_person_is_not_closed_by_code(world: World):
    tools = world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    assert tools.confirm_appointment(conversation.id)["ok"]
    assert tools.escalate(
        conversation.id, "AGENT_UNCERTAIN", "Not sure this is what they meant.", "Call them."
    )["ok"]
    assert conversation.status is ConversationStatus.PAUSED_FOR_HUMAN

    world.agent_replies(conversation)

    assert conversation.status is ConversationStatus.PAUSED_FOR_HUMAN
    assert conversation.outcome is None and closes(world) == 0
