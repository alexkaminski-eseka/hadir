"""The identity and consent gates on a conversation."""

from __future__ import annotations

import pytest

from hadir.engagement.domain.conversation import (
    RESULTS,
    Conversation,
    ConversationStatus,
    IdentityState,
    Outcome,
    Purpose,
)
from hadir.scheduling.domain.policy import PolicyWarning
from hadir.shared.errors import (
    ConversationNotActive,
    IdentityLocked,
    NotOffered,
    NotPermitted,
    NotVerified,
    NotYetShown,
    PatientHasNotAnswered,
    RuleViolation,
    WaitingForAPerson,
)

LATE = PolicyWarning.LATE_NEW_PATIENT


def conversation() -> Conversation:
    return Conversation(id="cnv-1", patient_id="pat-1", purpose=Purpose.OUTREACH)


def test_a_new_conversation_is_unverified():
    with pytest.raises(NotVerified):
        conversation().require_verified()


def test_a_correct_answer_verifies():
    conv = conversation()
    assert conv.record_identity_attempt(True, max_attempts=2) is IdentityState.VERIFIED
    conv.require_verified()


def test_two_wrong_answers_lock_the_identity_check():
    conv = conversation()
    assert conv.record_identity_attempt(False, max_attempts=2) is IdentityState.UNVERIFIED
    assert conv.record_identity_attempt(False, max_attempts=2) is IdentityState.FAILED

    with pytest.raises(IdentityLocked):
        conv.record_identity_attempt(True, max_attempts=2)  # even the right answer is too late
    with pytest.raises(NotVerified):
        conv.require_verified()


def test_one_wrong_answer_still_allows_a_correct_one():
    conv = conversation()
    conv.record_identity_attempt(False, max_attempts=2)
    assert conv.record_identity_attempt(True, max_attempts=2) is IdentityState.VERIFIED


def test_only_offered_slots_can_be_used():
    conv = conversation()
    conv.offer_slots(["slot-a"])

    conv.require_offered("slot-a")
    with pytest.raises(NotOffered):
        conv.require_offered("slot-b")


def test_an_acknowledgement_counts_for_one_slot_only():
    conv = conversation()
    conv.acknowledge("slot-a", LATE)

    assert conv.acknowledged_for("slot-a") == frozenset({LATE})
    assert conv.acknowledged_for("slot-b") == frozenset()


def test_a_paused_or_closed_conversation_is_not_active():
    paused = conversation()
    paused.pause()
    with pytest.raises(ConversationNotActive):
        paused.require_active()

    paused.resume()
    paused.require_active()

    closed = conversation()
    closed.close(Outcome.CONFIRMED)
    assert closed.status is ConversationStatus.CLOSED
    with pytest.raises(ConversationNotActive):
        closed.require_active()
    closed.resume()  # a closed conversation does not reopen
    assert closed.status is ConversationStatus.CLOSED


def test_the_first_outcome_is_kept():
    conv = conversation()
    conv.close(Outcome.RESCHEDULED)
    conv.close(Outcome.NO_RESPONSE)
    assert conv.outcome is Outcome.RESCHEDULED


# --- closing at the agent's request -------------------------------------------------
# The agent names the outcome, and a model can name the wrong one. So the conversation
# keeps the result its tools reached, and closes with nothing else.


def verified() -> Conversation:
    conv = conversation()
    conv.record_identity_attempt(True, max_attempts=2)
    return conv


@pytest.mark.parametrize("result", sorted(RESULTS))
def test_the_agent_closes_with_the_result_the_conversation_reached(result: Outcome):
    conv = verified()
    conv.record_result(result)

    conv.close_by_agent(result)

    assert (conv.status, conv.outcome) == (ConversationStatus.CLOSED, result)


@pytest.mark.parametrize("claimed", sorted(RESULTS))
def test_the_agent_cannot_close_with_a_result_that_did_not_happen(claimed: Outcome):
    nothing_happened, something_else_happened = verified(), verified()
    something_else_happened.record_result(
        Outcome.CONFIRMED if claimed is not Outcome.CONFIRMED else Outcome.RESCHEDULED
    )

    for conv in (nothing_happened, something_else_happened):
        with pytest.raises(RuleViolation):
            conv.close_by_agent(claimed)
        assert (conv.status, conv.outcome) == (ConversationStatus.ACTIVE, None)


def test_the_result_is_the_last_thing_that_happened():
    conv = verified()
    conv.record_result(Outcome.CONFIRMED)
    conv.record_result(Outcome.RESCHEDULED)

    with pytest.raises(RuleViolation, match="RESCHEDULED"):  # the refusal names the right one
        conv.close_by_agent(Outcome.CONFIRMED)
    conv.close_by_agent(Outcome.RESCHEDULED)

    assert conv.outcome is Outcome.RESCHEDULED


@pytest.mark.parametrize("claimed", [Outcome.ESCALATED, Outcome.CANCELLED, Outcome.NO_RESPONSE])
def test_some_outcomes_are_only_for_the_clinics_system_to_record(claimed: Outcome):
    conv = verified()

    with pytest.raises(NotPermitted):
        conv.close_by_agent(claimed)
    assert conv.status is ConversationStatus.ACTIVE

    conv.close(claimed)  # the system still can
    assert conv.outcome is claimed


def test_closing_as_unresolved_needs_the_identity_check():
    conv = conversation()

    with pytest.raises(NotVerified):
        conv.close_by_agent(Outcome.UNRESOLVED)
    assert conv.status is ConversationStatus.ACTIVE

    conv.record_identity_attempt(True, max_attempts=2)
    conv.close_by_agent(Outcome.UNRESOLVED)
    assert conv.outcome is Outcome.UNRESOLVED


def test_a_conversation_that_reached_a_result_is_not_closed_as_unresolved():
    conv = verified()
    conv.record_result(Outcome.CONFIRMED)

    with pytest.raises(RuleViolation, match="CONFIRMED"):
        conv.close_by_agent(Outcome.UNRESOLVED)
    assert conv.status is ConversationStatus.ACTIVE


@pytest.mark.parametrize("not_a_result", sorted(set(Outcome) - RESULTS))
def test_only_a_result_can_be_recorded_as_reached(not_a_result: Outcome):
    conv = conversation()

    with pytest.raises(ValueError, match="not a result"):
        conv.record_result(not_a_result)
    assert conv.result is None


# --- the patient's own answer -------------------------------------------------------
# A model can act before the patient has said anything. The conversation knows whether
# the patient has answered since the agent last wrote, and which times they have seen.


def test_a_new_conversation_has_no_answer_from_the_patient():
    with pytest.raises(PatientHasNotAnswered):
        conversation().require_answer()


def test_a_message_or_a_tap_from_the_patient_is_an_answer():
    conv = conversation()
    conv.patient_answered()

    conv.require_answer()


def test_the_agents_next_message_uses_the_answer_up():
    conv = conversation()
    conv.patient_answered()
    conv.agent_wrote()

    with pytest.raises(PatientHasNotAnswered):
        conv.require_answer()


def test_passing_the_identity_check_is_not_an_answer():
    conv = conversation()
    conv.record_identity_attempt(True, max_attempts=2)

    with pytest.raises(PatientHasNotAnswered):
        conv.require_answer()


def test_a_slot_offered_in_this_turn_has_not_been_shown_to_the_patient():
    conv = conversation()
    conv.offer_slots(["slot-a"])

    with pytest.raises(NotYetShown):
        conv.require_shown("slot-a")
    conv.agent_wrote()  # the list goes out
    conv.require_shown("slot-a")


def test_a_slot_that_was_never_offered_has_not_been_shown_either():
    conv = conversation()
    conv.agent_wrote()

    with pytest.raises(NotOffered):
        conv.require_shown("slot-b")


def test_offering_a_slot_again_does_not_hide_that_the_patient_has_seen_it():
    conv = conversation()
    conv.offer_slots(["slot-a"])
    conv.agent_wrote()
    conv.offer_slots(["slot-a", "slot-b"])  # an agent that keeps no state searches again

    conv.require_shown("slot-a")
    with pytest.raises(NotYetShown):
        conv.require_shown("slot-b")


# --- closing by code once a result is reached ---------------------------------------
# The clinic's system closes a conversation whose tools reached a result, so a result
# does not depend on the agent remembering to close.


@pytest.mark.parametrize("result", sorted(RESULTS))
def test_a_conversation_with_a_result_closes_with_it(result: Outcome):
    conv = conversation()
    conv.record_result(result)

    assert conv.close_if_resolved() is result
    assert conv.status is ConversationStatus.CLOSED and conv.outcome is result


def test_a_conversation_with_no_result_stays_open():
    conv = conversation()

    assert conv.close_if_resolved() is None
    assert conv.status is ConversationStatus.ACTIVE and conv.outcome is None


def test_a_conversation_waiting_for_a_person_is_not_closed_by_code():
    conv = conversation()
    conv.record_result(Outcome.RESCHEDULED)
    conv.pause()

    assert conv.close_if_resolved() is None
    assert conv.status is ConversationStatus.PAUSED_FOR_HUMAN and conv.outcome is None


def test_a_closed_conversation_is_not_closed_again():
    conv = conversation()
    conv.record_identity_attempt(True, max_attempts=2)
    conv.record_result(Outcome.CONFIRMED)
    conv.close_by_agent(Outcome.CONFIRMED)

    assert conv.close_if_resolved() is None
    assert conv.outcome is Outcome.CONFIRMED


# --- a hold on the booking, until a person has looked -------------------------------
# Someone other than the patient may be writing. The booking is not moved or changed
# until a person at the clinic has resolved the escalation that says so.


def test_a_held_booking_refuses_a_change_until_the_hold_is_released():
    conv = conversation()
    conv.require_free_to_change()  # nothing holds it yet

    conv.hold_changes("esc-1")

    with pytest.raises(WaitingForAPerson):
        conv.require_free_to_change()
    conv.release("esc-1")
    conv.require_free_to_change()


def test_a_booking_held_twice_stays_held_until_both_holds_are_released():
    conv = conversation()
    conv.hold_changes("esc-1")
    conv.hold_changes("esc-2")

    conv.release("esc-1")
    conv.release("esc-9")  # an escalation that never held it

    with pytest.raises(WaitingForAPerson):
        conv.require_free_to_change()
    conv.release("esc-2")
    conv.require_free_to_change()
