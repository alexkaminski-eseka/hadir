"""Aggregates as plain JSON values, and back."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import pytest

from hadir.engagement.domain.conversation import (
    CardKind,
    Conversation,
    Outcome,
    PendingCard,
    Purpose,
    ReasonCode,
)
from hadir.oversight.domain import Escalation, EscalationCategory, EscalationStatus, Urgency
from hadir.scheduling.domain import booking
from hadir.scheduling.domain.appointment import Appointment, AppointmentStatus
from hadir.scheduling.domain.policy import PolicyWarning
from hadir.scheduling.domain.slot import Slot, SlotState
from hadir.scheduling.domain.slot_types import SlotType
from hadir.scheduling.domain.waitlist import Offer
from hadir.shared.codec import from_plain, to_plain
from hadir.shared.events import Actor
from tests.builders import (
    CLINIC_DAY,
    NOW,
    TTL,
    at,
    booked,
    kept_after,
    make_appointment,
    make_entry,
    make_slot,
)
from tests.world import NEXT_DAY, make_world


def stored(value: Any) -> str:
    return json.dumps(to_plain(value))


def through_json(value: Any) -> Any:
    return from_plain(type(value), json.loads(stored(value)))


def test_a_slot_held_again_after_it_was_freed_comes_back_as_it_was():
    slot = booked(make_slot(SlotType.FOLLOW_UP, at(CLINIC_DAY, 9)), "apt-1")
    slot.free()
    slot.hold_for("cnv-1", NOW, TTL)

    back = through_json(slot)

    assert back == slot
    back.expire_hold_if_due(NOW + TTL)
    assert back.state is SlotState.FREED  # it remembers what it was before the hold


def test_an_appointment_a_waitlist_entry_and_an_offer_come_back_as_they_were():
    slot = make_slot(SlotType.NEW_CONSULT, at(CLINIC_DAY, 15, 40))
    appointment = make_appointment(slot, follows_visit_on=CLINIC_DAY - timedelta(days=10))
    appointment.move_to("slt-2", late_new_patient=True)
    entry = make_entry("wle-1", {SlotType.FOLLOW_UP, SlotType.SPIROMETRY}, is_new_patient=True)
    entry.offered_slot_ids.update({"slt-9", "slt-3"})
    offer = Offer("off-1", slot.id, entry.id, entry.patient_id, expires_at=NOW + TTL)
    offer.accept(NOW, "apt-7")

    assert through_json(appointment) == appointment
    assert through_json(appointment).follows_visit_on == CLINIC_DAY - timedelta(days=10)
    # A document written before the field existed: no earlier visit on record.
    older = {k: v for k, v in to_plain(appointment).items() if k != "follows_visit_on"}
    assert from_plain(type(appointment), older).follows_visit_on is None
    assert through_json(entry) == entry
    assert through_json(offer) == offer


def test_an_appointment_handed_to_a_person_comes_back_with_what_it_was_before():
    appointment = make_appointment(make_slot(SlotType.FOLLOW_UP, at(CLINIC_DAY, 9)))
    appointment.start_outreach()
    appointment.mark_escalated()

    back = through_json(appointment)

    assert back == appointment
    assert back.status is AppointmentStatus.ESCALATED
    assert back.status_before_handover is AppointmentStatus.IN_OUTREACH
    # And what a coordinator's resolve makes of it comes back too.
    back.back_from_a_person(to_the_agent=False)
    assert through_json(back) == back
    assert through_json(back).status is AppointmentStatus.RESOLVED_BY_PERSON
    assert '"status_before_handover": null' in stored(back)


def test_an_appointment_stored_before_it_remembered_a_hand_over_is_still_read():
    appointment = make_appointment(make_slot(SlotType.FOLLOW_UP, at(CLINIC_DAY, 9)))
    appointment.start_outreach()
    older = to_plain(appointment)
    del older["status_before_handover"]

    back = from_plain(Appointment, older)

    assert back == appointment and back.status_before_handover is None


def test_a_breathing_test_and_its_kept_time_come_back_tied_to_the_visit():
    consult = booked(make_slot(SlotType.NEW_CONSULT, at(CLINIC_DAY, 9), "consult"), "visit")
    visit = make_appointment(consult, "visit")
    kept = kept_after(consult)
    test = booking.book_paired_test(visit, consult, kept, "test", NOW, TTL)

    assert through_json(kept) == kept and through_json(kept).follows_slot_id == consult.id
    assert through_json(test) == test and through_json(test).paired_with == "visit"
    # What a late move and the doctor's word leave on the visit come back too.
    visit.test_to_arrange = True
    assert through_json(visit).test_to_arrange is True
    booking.release_paired_test(test, kept, visit, Actor.COORDINATOR)
    assert through_json(visit).test_not_needed is True and not through_json(visit).test_to_arrange
    assert through_json(kept) == kept and not through_json(kept).kept_for_a_visit
    assert through_json(test).status is AppointmentStatus.CANCELLED


def test_documents_stored_before_tests_were_booked_with_visits_are_still_read():
    consult = booked(make_slot(SlotType.NEW_CONSULT, at(CLINIC_DAY, 9), "consult"), "visit")
    visit = make_appointment(consult, "visit")
    new_fields = ("paired_with", "test_to_arrange", "test_not_needed")
    older_visit = {k: v for k, v in to_plain(visit).items() if k not in new_fields}
    older_slot = {k: v for k, v in to_plain(consult).items() if k != "follows_slot_id"}
    assert len(older_visit) == len(to_plain(visit)) - 3
    assert len(older_slot) == len(to_plain(consult)) - 1

    back, slot = from_plain(Appointment, older_visit), from_plain(Slot, older_slot)

    assert back == visit and slot == consult
    assert back.paired_with is None and not back.test_to_arrange and not back.test_not_needed
    assert slot.follows_slot_id is None and not slot.kept_for_a_visit


def test_a_conversation_comes_back_with_its_gates_as_they_were():
    conversation = Conversation("cnv-1", "pat-1", Purpose.OUTREACH, appointment_id="apt-1")
    conversation.record_identity_attempt(matched=False, max_attempts=2)
    conversation.record_identity_attempt(matched=True, max_attempts=2)
    conversation.offer_slots(["slt-2", "slt-1"])
    conversation.pending_card = PendingCard(
        CardKind.WARNING, "slt-2", PolicyWarning.LATE_NEW_PATIENT
    )
    conversation.acknowledge("slt-2", PolicyWarning.LATE_NEW_PATIENT)
    conversation.hold_changes("esc-1")
    conversation.patient_answered()
    conversation.reason, conversation.reason_note = ReasonCode.WORK_CONFLICT, "a shift"
    conversation.record_result(Outcome.RESCHEDULED)

    back = through_json(conversation)

    assert back == conversation
    assert back.acknowledged_for("slt-2") == frozenset({PolicyWarning.LATE_NEW_PATIENT})
    assert back.new_offers == {"slt-1", "slt-2"} and back.held_by == {"esc-1"}
    # The times of the last search keep the clinic's order: the patient's buttons follow it.
    assert back.latest_offers == ["slt-2", "slt-1"] and back.searched_since_reply is True


def test_an_escalation_comes_back_as_it_was():
    escalation = Escalation(
        id="esc-1",
        conversation_id="cnv-1",
        category=EscalationCategory.THIRD_PARTY,
        urgency=Urgency.ROUTINE,
        blocking=False,
        summary="Someone else may be writing.",
        suggested_action="Call the patient.",
        raised_at=NOW,
    )
    escalation.resolve(EscalationStatus.RESOLVED, by="coordinator", note="spoke to the patient")

    assert through_json(escalation) == escalation


def test_the_same_aggregate_always_gives_the_same_text():
    """A flush compares texts, so a set must not be written in the order it happens to have."""
    one = Conversation("cnv-1", "pat-1", Purpose.OUTREACH)
    other = Conversation("cnv-1", "pat-1", Purpose.OUTREACH)
    for slot_id in ("slt-3", "slt-1", "slt-2"):
        one.offer_slots([slot_id])
    for slot_id in ("slt-2", "slt-3", "slt-1"):
        other.offer_slots([slot_id])
    # The list of the last search is kept in its order on purpose. Give both the same
    # one, so that only the order the sets were filled in differs.
    for conversation in (one, other):
        conversation.agent_wrote()
        conversation.offer_slots(["slt-1"])

    assert one.latest_offers == other.latest_offers == ["slt-1"]
    assert stored(one) == stored(other)


def test_every_aggregate_of_a_clinic_in_use_comes_back_as_it_was():
    world = make_world()
    core = world.core
    conversation = world.start_verified(world.appointment_at(SlotType.FOLLOW_UP, 11, 20))
    world.moves_to_the_first_alternative(conversation)  # frees a slot, which makes an offer
    core.outreach_tools.escalate(conversation.id, "CLINICAL_QUESTION", "A question.", "Call.")
    other = world.start(world.appointment_at(SlotType.NEW_CONSULT, 10))
    core.outreach_tools.request_identity_check(other.id)
    world.clock.advance(minutes=1)

    kinds = (
        core.slots,
        core.appointments,
        core.waitlist,
        core.offers,
        core.conversations,
        core.escalation_records,
    )
    for repository in kinds:
        assert repository.all()
        for item in repository.all():
            assert through_json(item) == item
    assert any(c.pending_card for c in core.conversations.all())
    assert any(s.start.date() == NEXT_DAY for s in core.slots.all())


@dataclass
class Odd:
    id: str
    weight: complex = 1j


@dataclass
class Later:
    id: str
    added_since: int = 7


def test_a_type_it_does_not_know_is_an_error_in_both_directions():
    with pytest.raises(TypeError, match="complex cannot be stored"):
        to_plain(Odd("odd-1"))
    with pytest.raises(TypeError, match="cannot be read from storage"):
        from_plain(Odd, {"id": "odd-1", "weight": 1})
    with pytest.raises(TypeError, match="timedelta cannot be stored"):
        to_plain(timedelta(minutes=1))


def test_a_stored_field_the_class_does_not_have_is_an_error():
    """So a document cannot name a class to build, or carry anything along."""
    plain = to_plain(make_slot(SlotType.FOLLOW_UP, at(CLINIC_DAY, 9)))

    with pytest.raises(ValueError, match="a field the class does not: __class__"):
        from_plain(Slot, plain | {"__class__": "os.system"})


def test_a_field_added_since_a_document_was_written_takes_its_default():
    assert from_plain(Later, {"id": "later-1"}) == Later("later-1", added_since=7)


def test_a_value_of_the_wrong_kind_is_an_error():
    plain = to_plain(make_slot(SlotType.FOLLOW_UP, at(CLINIC_DAY, 9)))

    with pytest.raises(ValueError, match="expected a stored int"):
        from_plain(Slot, plain | {"minutes": "15"})
    with pytest.raises(ValueError, match="is not a valid SlotState"):
        from_plain(Slot, plain | {"state": "STOLEN"})
