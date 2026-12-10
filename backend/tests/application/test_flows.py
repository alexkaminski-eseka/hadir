"""End-to-end flows through the tools, with a test acting as agent and as patient.

No LLM is involved. These prove the loop itself: reschedule, backfill, the late
new-patient rule, and what each party can and cannot do.
"""

from __future__ import annotations

import json
from datetime import timedelta

from hadir.engagement.domain.conversation import ConversationStatus, Outcome, Purpose
from hadir.oversight.projections.grid import CardState
from hadir.scheduling.domain.appointment import Appointment, AppointmentStatus, Modality
from hadir.scheduling.domain.policy import NoVideo
from hadir.scheduling.domain.slot import SlotState
from hadir.scheduling.domain.slot_types import SlotType
from hadir.scheduling.domain.waitlist import OfferStatus
from hadir.shared.events import Actor, Ctx, EventType, events_of
from tests.builders import CLINIC_DAY, NOW, TTL, at, make_slot
from tests.world import NEXT_DAY, World

LATE = "LATE_NEW_PATIENT"


def card_for(world: World, slot_id: str):
    slot = world.core.slots.get(slot_id)
    return next(card for card in world.core.grid(slot.start.date()) if card.slot_id == slot_id)


# --- reschedule, then backfill ----------------------------------------------


def test_a_patient_is_rebooked_and_the_freed_slot_is_refilled_from_the_waitlist(world: World):
    core, tools = world.core, world.core.outreach_tools
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    old_slot_id = appointment.slot_id
    plan = core.prepare_run(CLINIC_DAY, "run-test")
    assert appointment.id in plan.reserved_for_demo

    # The agent finds out what is in the way and rebooks.
    conversation = world.start_verified(appointment)
    alternatives = tools.find_alternatives(conversation.id, time_of_day="early_morning")
    choice = alternatives["alternatives"][0]
    assert choice["start_label"] == "Thursday 10 December at 08:00"
    world.next_turn(conversation)  # the list goes out and the patient picks the first time
    assert tools.hold_slot(conversation.id, choice["slot_id"])["ok"]
    rebooked = tools.reschedule(conversation.id, choice["slot_id"])
    assert rebooked["ok"] and rebooked["prep_required"] is True
    assert tools.record_reason(conversation.id, "WORK_CONFLICT", "meeting at nine")["ok"]
    prep = tools.get_prep_instructions(conversation.id)
    assert prep["required"] and prep["text"].startswith("PLACEHOLDER")
    assert tools.end_conversation(conversation.id, "RESCHEDULED")["ok"]

    assert appointment.status is AppointmentStatus.RESCHEDULED
    assert appointment.slot_id == choice["slot_id"]
    assert conversation.status is ConversationStatus.CLOSED

    # Freeing the 09:00 slot started a backfill offer by itself.
    assert card_for(world, old_slot_id).state is CardState.OFFER_PENDING
    backfill = world.backfill_conversation_for(old_slot_id)
    assert backfill.purpose is Purpose.BACKFILL
    assert backfill.patient_id != conversation.patient_id

    # The waitlist patient verifies, sees the offer and accepts.
    world.verify(backfill)
    offer = core.backfill_tools.get_offer(backfill.id)
    assert offer["slot"]["start_label"] == "Wednesday 9 December at 09:00"
    world.next_turn(backfill)  # the offer goes out and the patient says yes
    assert core.backfill_tools.accept_offer(backfill.id)["status"] == "BOOKED"

    card = card_for(world, old_slot_id)
    assert card.state is CardState.REFILLED
    ledger = core.ledger("run-test")
    assert (ledger.rescheduled, ledger.slots_freed, ledger.slots_refilled) == (1, 1, 1)
    assert ledger.refilled_value_aed == 800
    assert ledger.minutes_saved == core.config.minutes_per_manual_call


def test_a_hold_that_runs_out_is_reported_and_the_patient_can_try_again(world: World):
    tools = world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    slot_id = tools.find_alternatives(conversation.id)["alternatives"][0]["slot_id"]
    world.next_turn(conversation)
    assert tools.hold_slot(conversation.id, slot_id)["ok"]

    world.clock.advance(minutes=11)
    expired = tools.reschedule(conversation.id, slot_id)
    assert expired["code"] == "HOLD_EXPIRED"
    assert len(events_of(world.core.log, EventType.HOLD_EXPIRED)) == 1

    assert tools.hold_slot(conversation.id, slot_id)["ok"]
    assert tools.reschedule(conversation.id, slot_id)["ok"]


def test_holding_a_second_slot_releases_the_first(world: World):
    tools = world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    first, second = (
        item["slot_id"] for item in tools.find_alternatives(conversation.id)["alternatives"][:2]
    )
    world.next_turn(conversation)

    tools.hold_slot(conversation.id, first)
    tools.hold_slot(conversation.id, second)

    assert world.core.slots.get(first).state is SlotState.OPEN
    assert world.core.slots.get(second).state is SlotState.HELD


def test_confirming_keeps_the_appointment_and_frees_nothing(world: World):
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    conversation = world.start_verified(appointment)

    assert world.core.outreach_tools.confirm_appointment(conversation.id)["status"] == "CONFIRMED"

    assert appointment.status is AppointmentStatus.CONFIRMED
    assert events_of(world.core.log, EventType.SLOT_FREED) == []


# --- slot-type rules through the tools ----------------------------------------


def test_a_follow_up_can_switch_to_video_but_a_breathing_test_cannot(world: World):
    tools = world.core.outreach_tools
    follow_up = world.start_verified(world.demo_appointment(SlotType.FOLLOW_UP))
    spirometry = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))

    assert tools.convert_to_video(follow_up.id) == {"ok": True, "modality": "VIDEO"}
    refused = tools.convert_to_video(spirometry.id)
    assert refused["code"] == "VIDEO_NOT_ALLOWED"
    assert world.demo_appointment(SlotType.SPIROMETRY).modality.value == "IN_PERSON"


# --- video only soon after the earlier visit ------------------------------------
# From the clinic's consultant: a video visit is only for a follow-up within 14 days
# of the visit it follows. The seed puts the live participant's follow-up nine days
# after its earlier visit, so Tuesday 15 December is the fifteenth day.

FIFTEENTH_DAY = CLINIC_DAY + timedelta(days=6)


def a_follow_up_too_long_after(world: World) -> Appointment:
    return next(
        a
        for a in world.core.appointments.all()
        if world.core.scheduling.why_not_video(a.id) is NoVideo.OUTSIDE_WINDOW
    )


def shown_a_time_on(world: World, conversation, day) -> str:
    """A time on that day, listed for the patient, who has answered."""
    found = world.core.outreach_tools.find_alternatives(
        conversation.id, date_from=day.isoformat(), date_to=day.isoformat()
    )
    world.next_turn(conversation)
    return found["alternatives"][0]["slot_id"]


def test_a_follow_up_too_long_after_the_earlier_visit_cannot_switch_to_video(world: World):
    tools = world.core.outreach_tools
    appointment = a_follow_up_too_long_after(world)
    conversation = world.start_verified(appointment)

    context = tools.get_context(conversation.id)
    found = tools.find_alternatives(conversation.id)
    refused = tools.convert_to_video(conversation.id)

    assert context["appointment"]["video_allowed"] is False and found["video_allowed"] is False
    assert (refused["ok"], refused["code"]) == (False, "VIDEO_NOT_ALLOWED")
    assert "within 14 days" in refused["message"]
    assert appointment.modality is Modality.IN_PERSON and conversation.result is None
    assert not events_of(world.core.log, EventType.APPOINTMENT_CONVERTED_TO_VIDEO)
    # The day of the earlier visit stays in the clinic's records: the agent is not given it.
    assert appointment.follows_visit_on is not None
    given = json.dumps([context, found, refused])
    assert appointment.follows_visit_on.isoformat() not in given
    # The visit can still be confirmed as it stands.
    assert tools.confirm_appointment(conversation.id)["ok"]


def test_the_context_says_whether_this_visit_can_be_a_video_visit(world: World):
    tools = world.core.outreach_tools

    def allowed(appointment: Appointment) -> bool:
        conversation = world.start_verified(appointment)
        return tools.get_context(conversation.id)["appointment"]["video_allowed"]

    assert allowed(world.demo_appointment(SlotType.FOLLOW_UP)) is True
    assert allowed(a_follow_up_too_long_after(world)) is False
    assert allowed(world.demo_appointment(SlotType.SPIROMETRY)) is False


def test_a_video_visit_moved_past_the_days_allowed_is_in_person_again_and_the_agent_is_told(
    world: World,
):
    tools = world.core.outreach_tools
    world.core.prepare_run(CLINIC_DAY, "run-test")  # the ledger counts visits flagged at risk
    appointment = world.demo_appointment(SlotType.FOLLOW_UP)
    assert appointment.follows_visit_on + timedelta(days=15) == FIFTEENTH_DAY
    conversation = world.start_verified(appointment)
    slot_id = shown_a_time_on(world, conversation, FIFTEENTH_DAY)

    assert tools.convert_to_video(conversation.id) == {"ok": True, "modality": "VIDEO"}
    assert tools.hold_slot(conversation.id, slot_id)["ok"]
    moved = tools.reschedule(conversation.id, slot_id)

    assert moved["ok"] and moved["modality"] == "IN_PERSON"
    assert "in-person visit again" in moved["note"] and "14 days" in moved["note"]
    # The agent may pass the note on as it is: it gives no order and has no long dash.
    assert "patient" not in moved["note"] and not set(moved["note"]) & {"\u2014", "\u2013"}
    assert appointment.modality is Modality.IN_PERSON
    assert conversation.result is Outcome.RESCHEDULED
    # The patient's own screen and the audit trail say the same.
    assert world.core.engagement.visit_for_patient(conversation.id)["modality"] == "IN_PERSON"
    (event,) = events_of(world.core.log, EventType.APPOINTMENT_RESCHEDULED)
    assert event.payload["modality"] == "IN_PERSON"
    ledger = world.core.ledger()
    assert (ledger.rescheduled, ledger.converted_to_video) == (1, 0)


def test_a_video_visit_moved_within_the_days_allowed_stays_a_video_visit(world: World):
    tools = world.core.outreach_tools
    appointment = world.demo_appointment(SlotType.FOLLOW_UP)
    conversation = world.start_verified(appointment)
    slot_id = shown_a_time_on(world, conversation, NEXT_DAY)

    assert tools.convert_to_video(conversation.id)["ok"]
    assert tools.hold_slot(conversation.id, slot_id)["ok"]
    moved = tools.reschedule(conversation.id, slot_id)

    assert moved["ok"] and moved["modality"] == "VIDEO" and "note" not in moved
    assert appointment.modality is Modality.VIDEO
    assert world.core.engagement.visit_for_patient(conversation.id)["modality"] == "VIDEO"


def test_a_visit_moved_past_the_days_allowed_can_no_longer_switch_to_video(world: World):
    tools = world.core.outreach_tools
    appointment = world.demo_appointment(SlotType.FOLLOW_UP)
    conversation = world.start_verified(appointment)
    slot_id = shown_a_time_on(world, conversation, FIFTEENTH_DAY)
    assert tools.get_context(conversation.id)["appointment"]["video_allowed"] is True

    assert tools.hold_slot(conversation.id, slot_id)["ok"]
    assert tools.reschedule(conversation.id, slot_id)["modality"] == "IN_PERSON"

    assert tools.get_context(conversation.id)["appointment"]["video_allowed"] is False
    assert tools.convert_to_video(conversation.id)["code"] == "VIDEO_NOT_ALLOWED"
    assert appointment.modality is Modality.IN_PERSON
    assert conversation.result is Outcome.RESCHEDULED


def test_prep_text_exists_only_where_prep_is_required(world: World):
    tools = world.core.outreach_tools
    follow_up = world.start_verified(world.demo_appointment(SlotType.FOLLOW_UP))
    assert tools.get_prep_instructions(follow_up.id) == {"ok": True, "required": False}


# --- the late new-patient rule ------------------------------------------------


def test_a_new_patient_is_steered_to_slots_that_leave_time_for_a_test(world: World):
    conversation = world.start_verified(world.demo_appointment(SlotType.NEW_CONSULT))

    alternatives = world.core.outreach_tools.find_alternatives(conversation.id)["alternatives"]

    assert alternatives[0]["why"] == "SAME_DAY_TEST"
    assert all(item["warning"] is None for item in alternatives)  # late slots are not volunteered


def test_a_late_slot_needs_the_patients_own_tap_before_it_can_be_booked(world: World):
    core, tools = world.core, world.core.outreach_tools
    appointment = world.demo_appointment(SlotType.NEW_CONSULT)
    conversation = world.start_verified(appointment)
    late_slot = world.open_slot(SlotType.NEW_CONSULT, NEXT_DAY, 15, 40)

    # The patient asks for 15:40 by name. It is offered last, with a warning.
    alternatives = tools.find_alternatives(
        conversation.id, requested_start=late_slot.start.isoformat()
    )["alternatives"]
    assert alternatives[-1]["slot_id"] == late_slot.id
    assert alternatives[-1]["warning"] == LATE and alternatives[-1]["why"] == "LATE_SLOT"
    assert all(item["warning"] is None for item in alternatives[:-1])
    world.next_turn(conversation)  # the list goes out and the patient asks for 15:40 again

    # The agent cannot hold or book it, however it tries.
    assert tools.hold_slot(conversation.id, late_slot.id)["code"] == "WARNING_NOT_ACKNOWLEDGED"
    assert tools.reschedule(conversation.id, late_slot.id)["code"] == "WARNING_NOT_ACKNOWLEDGED"

    # Showing the card does not count as consent. Asking twice does not either.
    assert tools.request_acknowledgement(conversation.id, late_slot.id, LATE)["status"] == "PENDING"
    assert tools.request_acknowledgement(conversation.id, late_slot.id, LATE)["status"] == "PENDING"
    assert tools.hold_slot(conversation.id, late_slot.id)["code"] == "WARNING_NOT_ACKNOWLEDGED"

    # The patient sees the clinic's wording and taps Book anyway.
    card = core.patient.pending_card(conversation.id)
    assert card["kind"] == "WARNING" and card["choices"] == ["book_anyway", "show_earlier"]
    assert "second visit" in card["text"]
    answer = core.patient.acknowledge(conversation.id, "book_anyway")
    assert answer["slot_id"] == late_slot.id

    # Now the normal tools work, and the booking carries a badge for the coordinator.
    assert tools.hold_slot(conversation.id, late_slot.id)["ok"]
    booked = tools.reschedule(conversation.id, late_slot.id)
    assert booked["ok"] and booked["late_new_patient"] is True
    assert "late new patient" in card_for(world, late_slot.id).badges

    # The audit trail shows the patient's acknowledgement before the booking.
    order = [e.type for e in core.log.all() if e.conversation_id == conversation.id]
    acknowledged = order.index(EventType.POLICY_WARNING_ACKNOWLEDGED)
    assert acknowledged < order.index(EventType.APPOINTMENT_RESCHEDULED)
    acknowledgement = events_of(core.log, EventType.POLICY_WARNING_ACKNOWLEDGED)[0]
    assert acknowledgement.actor is Actor.PATIENT


def test_accepting_one_late_slot_does_not_unlock_another(world: World):
    core, tools = world.core, world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.NEW_CONSULT))
    accepted = world.open_slot(SlotType.NEW_CONSULT, NEXT_DAY, 15, 40)
    other = world.open_slot(SlotType.NEW_CONSULT, CLINIC_DAY, 15, 40)
    for slot in (accepted, other):
        tools.find_alternatives(conversation.id, requested_start=slot.start.isoformat())
    world.next_turn(conversation)

    tools.request_acknowledgement(conversation.id, accepted.id, LATE)
    core.patient.acknowledge(conversation.id, "book_anyway")

    assert tools.hold_slot(conversation.id, other.id)["code"] == "WARNING_NOT_ACKNOWLEDGED"
    assert tools.hold_slot(conversation.id, accepted.id)["ok"]


def test_choosing_earlier_times_records_no_consent(world: World):
    core, tools = world.core, world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.NEW_CONSULT))
    late_slot = world.open_slot(SlotType.NEW_CONSULT, NEXT_DAY, 15, 40)
    tools.find_alternatives(conversation.id, requested_start=late_slot.start.isoformat())
    world.next_turn(conversation)
    tools.request_acknowledgement(conversation.id, late_slot.id, LATE)

    answer = core.patient.acknowledge(conversation.id, "show_earlier")

    assert answer["choice"] == "show_earlier"
    assert core.patient.pending_card(conversation.id) is None
    assert tools.hold_slot(conversation.id, late_slot.id)["code"] == "WARNING_NOT_ACKNOWLEDGED"
    assert events_of(core.log, EventType.POLICY_WARNING_ACKNOWLEDGED) == []


def test_a_warning_cannot_be_requested_for_a_slot_that_has_none(world: World):
    tools = world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.NEW_CONSULT))
    slot_id = tools.find_alternatives(conversation.id)["alternatives"][0]["slot_id"]

    assert tools.request_acknowledgement(conversation.id, slot_id, LATE)["code"] == "RULE_VIOLATION"


# --- backfill conversations ---------------------------------------------------


def free_a_slot_by_reschedule(world: World) -> str:
    conversation = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    return world.moves_to_the_first_alternative(conversation)


def test_a_waitlist_offer_is_locked_until_that_patient_verifies(world: World):
    tools = world.core.backfill_tools
    backfill = world.backfill_conversation_for(free_a_slot_by_reschedule(world))

    context = tools.get_context(backfill.id)
    assert context["summary"] == "a waitlist request" and "appointment" not in context
    assert tools.get_offer(backfill.id)["code"] == "NOT_VERIFIED"
    assert tools.accept_offer(backfill.id)["code"] == "NOT_VERIFIED"


def test_an_offer_shows_the_slot_and_nothing_about_who_gave_it_up(world: World):
    backfill = world.backfill_conversation_for(free_a_slot_by_reschedule(world))
    world.verify(backfill)

    offer = world.core.backfill_tools.get_offer(backfill.id)

    assert set(offer) == {"ok", "status", "expires_at", "slot", "warning"}
    assert set(offer["slot"]) == {"type", "type_label", "start", "start_label", "duration_minutes"}


def test_declining_passes_the_slot_to_the_next_person(world: World):
    core, tools = world.core, world.core.backfill_tools
    slot_id = free_a_slot_by_reschedule(world)
    first = world.backfill_conversation_for(slot_id)
    world.patient_writes(first)  # "I cannot make that day"

    assert tools.decline_offer(first.id, "cannot make that day")["status"] == "DECLINED"

    second = world.backfill_conversation_for(slot_id)
    assert second.id != first.id and second.patient_id != first.patient_id
    pending = [o for o in core.offers.all() if o.status is OfferStatus.PENDING]
    assert [o.slot_id for o in pending] == [slot_id]


def test_an_unanswered_offer_closes_its_conversation_and_moves_on(world: World):
    core = world.core
    slot_id = free_a_slot_by_reschedule(world)
    first = world.backfill_conversation_for(slot_id)

    world.clock.advance(minutes=21)
    core.backfill.expire_due()

    assert first.status is ConversationStatus.CLOSED and first.outcome.value == "NO_RESPONSE"
    assert world.backfill_conversation_for(slot_id).id != first.id


def test_a_late_slot_reaches_a_new_patient_last_and_still_needs_their_tap(world: World):
    core, tools = world.core, world.core.backfill_tools
    # A returning patient holds a late new-consult slot, and a coordinator cancels it.
    late_slot = core.slots.add(make_slot(SlotType.NEW_CONSULT, at(NEXT_DAY, 15, 40), "late-slot"))
    patient_id = world.data.patients[0].id
    appointment = core.appointments.add(
        Appointment("apt-late", patient_id, late_slot.id, SlotType.NEW_CONSULT, False)
    )
    late_slot.hold_for(appointment.id, NOW, TTL)
    late_slot.book(appointment.id, appointment.id, NOW)
    core.scheduling.cancel(appointment.id, Ctx(Actor.COORDINATOR))

    # First offer: the returning patient on the waitlist, for whom there is no warning.
    first = world.backfill_conversation_for(late_slot.id)
    first_entry = core.waitlist.get(core.offers.get(first.offer_id).waitlist_entry_id)
    assert first_entry.is_new_patient is False
    world.verify(first)
    assert tools.get_offer(first.id)["warning"] is None
    world.next_turn(first)  # the offer goes out and the patient says no
    assert tools.decline_offer(first.id)["ok"]

    # Only then a new patient, and the offer carries the warning.
    second = world.backfill_conversation_for(late_slot.id)
    world.verify(second)
    assert tools.get_offer(second.id)["warning"] == LATE
    world.next_turn(second)  # the offer goes out and the patient says yes
    assert tools.accept_offer(second.id)["code"] == "WARNING_NOT_ACKNOWLEDGED"

    assert tools.request_acknowledgement(second.id, LATE)["status"] == "PENDING"
    core.patient.acknowledge(second.id, "book_anyway")
    booked = tools.accept_offer(second.id)
    assert booked["status"] == "BOOKED"
    # No breathing test fits after it, so the visit is marked for a person to arrange one.
    assert booked["test_to_arrange"] is True and booked["paired_test_start_label"] is None
    assert {"late new patient", "test to arrange"} <= set(card_for(world, late_slot.id).badges)
