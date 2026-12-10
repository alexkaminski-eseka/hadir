"""The short answers a patient's screen offers as buttons.

A tap sends the text as an ordinary message. These tests prove what is suggested
and when. That a tapped answer does what it says is proven with the keyword stub.
"""

from __future__ import annotations

from hadir.engagement.application.service import (
    CONFIRM_REPLY,
    OTHER_TIME_REPLY,
    PASS_OFFER_REPLY,
    TAKE_OFFER_REPLY,
    VIDEO_REPLY,
)
from hadir.engagement.domain.conversation import Conversation, Outcome
from hadir.oversight.domain import EscalationCategory
from hadir.scheduling.domain.slot_types import SlotType
from hadir.shared.events import SYSTEM
from tests.world import World


def suggested(world: World, conversation: Conversation) -> list[dict[str, str]]:
    return world.core.engagement.suggested_replies(conversation.id)


def as_buttons(alternatives: list[dict]) -> list[dict[str, str]]:
    return [
        {"label": slot["start_label"], "text": f"{slot['start_label']}, please."}
        for slot in alternatives
    ]


def test_nothing_is_suggested_before_the_identity_check(world: World):
    visit = world.start(world.demo_appointment(SlotType.FOLLOW_UP))
    mover = world.start_verified(world.appointment_at(SlotType.FOLLOW_UP, 11, 20))
    waitlist = world.backfill_conversation_for(world.moves_to_the_first_alternative(mover))

    assert suggested(world, visit) == []
    assert suggested(world, waitlist) == []

    world.core.outreach_tools.request_identity_check(visit.id)
    assert suggested(world, visit) == []  # the form is on the screen, and it is not passed


def test_a_verified_patient_can_confirm_ask_for_another_time_or_for_video(world: World):
    follow_up = world.start_verified(world.demo_appointment(SlotType.FOLLOW_UP))
    breathing_test = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))

    assert suggested(world, follow_up) == [CONFIRM_REPLY, OTHER_TIME_REPLY, VIDEO_REPLY]
    # A breathing test has to be in person, so video is not suggested.
    assert suggested(world, breathing_test) == [CONFIRM_REPLY, OTHER_TIME_REPLY]


def test_a_visit_already_by_video_is_not_offered_video_again(world: World):
    conversation = world.start_verified(world.demo_appointment(SlotType.FOLLOW_UP))
    assert world.core.outreach_tools.convert_to_video(conversation.id)["ok"]

    assert VIDEO_REPLY not in suggested(world, conversation)


def test_the_listed_times_become_buttons_once_the_list_has_gone_out(world: World):
    tools = world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.FOLLOW_UP))
    before = suggested(world, conversation)

    found = tools.find_alternatives(conversation.id)["alternatives"]
    assert len(found) > 1
    # Found in this turn: the agent has not sent the list yet, so no time is a button.
    assert suggested(world, conversation) == before

    world.agent_replies(conversation)
    assert suggested(world, conversation) == as_buttons(found)

    # The buttons stay while the patient thinks, also when they write something else.
    world.patient_writes(conversation)
    assert suggested(world, conversation) == as_buttons(found)


def test_a_late_time_for_a_new_patient_comes_last_as_the_clinic_ranks_it(world: World):
    tools = world.core.outreach_tools
    appointment = world.demo_appointment(SlotType.NEW_CONSULT)
    conversation = world.start_verified(appointment)
    late = world.slot_of(appointment).start.replace(hour=15, minute=40)

    found = tools.find_alternatives(conversation.id, requested_start=late.isoformat())
    world.agent_replies(conversation)

    assert found["alternatives"][-1]["warning"] == "LATE_NEW_PATIENT"
    assert suggested(world, conversation) == as_buttons(found["alternatives"])
    assert suggested(world, conversation)[-1]["label"].endswith("at 15:40")


def test_a_later_search_replaces_the_list_and_two_in_one_turn_are_joined(world: World):
    tools = world.core.outreach_tools
    conversation = world.start_verified(world.demo_appointment(SlotType.FOLLOW_UP))
    first = tools.find_alternatives(conversation.id)["alternatives"]
    world.next_turn(conversation)

    morning = tools.find_alternatives(conversation.id, time_of_day="morning")["alternatives"]
    afternoon = tools.find_alternatives(conversation.id, time_of_day="afternoon")["alternatives"]
    world.agent_replies(conversation)

    joined = []
    for slot in [*morning, *afternoon]:
        if slot not in joined:
            joined.append(slot)
    assert morning and afternoon and first
    assert suggested(world, conversation) == as_buttons(joined)

    # A turn with no search keeps the list. A search that finds nothing empties it.
    world.next_turn(conversation)
    assert suggested(world, conversation) == as_buttons(joined)
    assert tools.find_alternatives(conversation.id, date_to="2020-01-01")["alternatives"] == []
    world.agent_replies(conversation)
    assert suggested(world, conversation)[0] == CONFIRM_REPLY


def test_a_time_that_someone_else_took_is_no_longer_a_button(world: World):
    tools = world.core.outreach_tools
    conversation = world.start_verified(world.appointment_at(SlotType.FOLLOW_UP, 11, 20))
    found = tools.find_alternatives(conversation.id)["alternatives"]
    world.agent_replies(conversation)

    other = world.start_verified(world.appointment_at(SlotType.FOLLOW_UP, 9, 0))
    assert tools.find_alternatives(other.id)["alternatives"][0] == found[0]
    world.next_turn(other)
    assert tools.hold_slot(other.id, found[0]["slot_id"])["ok"]

    assert suggested(world, conversation) == as_buttons(found[1:])


def test_nothing_is_suggested_while_a_card_waits_or_after_the_chat_stops(world: World):
    tools = world.core.outreach_tools
    appointment = world.demo_appointment(SlotType.NEW_CONSULT)
    conversation = world.start_verified(appointment)
    late = world.slot_of(appointment).start.replace(hour=15, minute=40)
    found = tools.find_alternatives(conversation.id, requested_start=late.isoformat())
    world.next_turn(conversation)
    asked = tools.request_acknowledgement(
        conversation.id, found["alternatives"][-1]["slot_id"], "LATE_NEW_PATIENT"
    )
    assert asked["status"] == "PENDING"
    assert suggested(world, conversation) == []  # the card has its own two buttons

    paused = world.start_verified(world.demo_appointment(SlotType.FOLLOW_UP))
    world.core.handover.escalate(
        paused, EscalationCategory.DISTRESS, "distress", "call the patient", SYSTEM.actor
    )
    assert suggested(world, paused) == []

    closed = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    assert tools.confirm_appointment(closed.id)["ok"]
    closed.close(Outcome.CONFIRMED)
    assert suggested(world, closed) == []


def test_a_waitlist_patient_can_take_the_time_or_pass(world: World):
    mover = world.start_verified(world.appointment_at(SlotType.FOLLOW_UP, 11, 20))
    waitlist = world.backfill_conversation_for(world.moves_to_the_first_alternative(mover))
    world.verify(waitlist)

    assert suggested(world, waitlist) == [TAKE_OFFER_REPLY, PASS_OFFER_REPLY]
