"""The keyword stub goes through the same pipeline and tools as the real agent will.

These tests double as an end-to-end check of the pipeline with a reactive
agent: forms, cards, bookings and the backfill offer, with no model involved.
"""

from __future__ import annotations

import asyncio

import pytest

from hadir.agents.runner import ConversationRunner
from hadir.agents.stub import CARD, HELD, StubAgent
from hadir.engagement.domain.conversation import Conversation, ConversationStatus, Outcome
from hadir.scheduling.domain.appointment import AppointmentStatus, Modality
from hadir.scheduling.domain.slot_types import SlotType
from hadir.shared.events import EventType, events_of
from tests.builders import CLINIC_DAY, at
from tests.world import World


class Chat:
    def __init__(self, world: World) -> None:
        self.world = world
        self.runner = ConversationRunner(world.core, StubAgent())

    def open(self, conversation: Conversation, *, verify: bool = True) -> list[str]:
        sent = asyncio.run(self.runner.open(conversation.id))
        if verify:
            birthday = self.world.dob(conversation.patient_id)
            sent = asyncio.run(self.runner.on_identity_submitted(conversation.id, birthday))
        return [message.text for message in sent]

    def say(self, conversation: Conversation, text: str) -> list[str]:
        sent = asyncio.run(self.runner.on_patient_message(conversation.id, text))
        return [message.text for message in sent]

    def tap(self, conversation: Conversation, choice: str) -> list[str]:
        sent = asyncio.run(self.runner.on_acknowledgement(conversation.id, choice))
        return [message.text for message in sent]


@pytest.fixture
def chat(world: World) -> Chat:
    return Chat(world)


def test_the_opening_asks_for_the_form_and_says_nothing_about_the_booking(world, chat):
    conversation = world.start(world.demo_appointment(SlotType.SPIROMETRY))

    (opening,) = chat.open(conversation, verify=False)
    (nudge,) = chat.say(conversation, "what is this about?")

    assert "date of birth" in opening and "09:00" not in opening and "breathing" not in opening
    assert "form" in nudge and "09:00" not in nudge
    assert world.core.patient.pending_card(conversation.id) == {"kind": "IDENTITY_FORM"}
    assert events_of(world.core.log, EventType.GUARD_TRIGGERED) == []


def test_confirming_sends_the_clinics_preparation_text(world, chat):
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    conversation = world.start(appointment)

    (summary,) = chat.open(conversation)
    confirmed, prep = chat.say(conversation, "1")

    assert "breathing test" in summary and "09:00" in summary
    assert confirmed.startswith("Confirmed.")
    assert prep == world.core.texts.prep(SlotType.SPIROMETRY, conversation.language)
    assert appointment.status is AppointmentStatus.CONFIRMED
    assert (conversation.status, conversation.outcome) == (
        ConversationStatus.CLOSED,
        Outcome.CONFIRMED,
    )


def test_rebooking_frees_the_old_slot_and_the_next_person_takes_it(world, chat):
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    old_slot_id = appointment.slot_id
    conversation = world.start(appointment)
    chat.open(conversation)

    (listing,) = chat.say(conversation, "2")
    done, _prep = chat.say(conversation, "a")

    assert "A) Wednesday 9 December at 10:30" in listing
    assert done == "Done. You are now booked for Wednesday 9 December at 10:30."
    assert world.slot_of(appointment).start == at(CLINIC_DAY, 10, 30)
    assert conversation.outcome is Outcome.RESCHEDULED

    # The freed 09:00 slot is offered to the waitlist, and that patient accepts it.
    offer_chat = world.backfill_conversation_for(old_slot_id)
    (offer,) = chat.open(offer_chat)
    (booked,) = chat.say(offer_chat, "yes")

    assert "has opened on Wednesday 9 December at 09:00" in offer
    assert booked == "Done. You are booked for Wednesday 9 December at 09:00."
    assert offer_chat.outcome is Outcome.OFFER_ACCEPTED
    assert world.core.ledger().slots_refilled == 1


def test_a_declined_offer_is_recorded(world, chat):
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    old_slot_id = appointment.slot_id
    conversation = world.start(appointment)
    chat.open(conversation)
    chat.say(conversation, "2")
    chat.say(conversation, "a")
    offer_chat = world.backfill_conversation_for(old_slot_id)
    chat.open(offer_chat)

    (reply,) = chat.say(offer_chat, "no")

    assert reply == "No problem. You stay on the waitlist."
    assert offer_chat.outcome is Outcome.OFFER_DECLINED


def test_a_new_patient_gets_the_warning_card_before_a_late_slot(world, chat):
    appointment = world.demo_appointment(SlotType.NEW_CONSULT)
    conversation = world.start(appointment)
    chat.open(conversation)

    (listing,) = chat.say(conversation, "late")
    assert "D) Wednesday 9 December at 15:40" in listing and "may not fit" in listing

    # Choosing the late slot shows the clinic's warning. Nothing is booked yet.
    assert chat.say(conversation, "d") == [CARD]
    assert world.core.patient.pending_card(conversation.id)["kind"] == "WARNING"
    assert world.slot_of(appointment).start == at(CLINIC_DAY, 10, 40)

    # "Show earlier times" lists the options again and still books nothing.
    (again,) = chat.tap(conversation, "show_earlier")
    assert "A) Wednesday 9 December at 11:20" in again
    assert world.slot_of(appointment).start == at(CLINIC_DAY, 10, 40)

    # Insisting is allowed: the patient accepts the warning, and the slot is theirs.
    assert chat.say(conversation, "d") == [CARD]
    (done,) = chat.tap(conversation, "book_anyway")
    # No breathing test fits after the last consult of the day, and the patient is told.
    assert done == (
        "Done. You are now booked for Wednesday 9 December at 15:40. "
        "The clinic team will contact you to arrange your breathing test."
    )
    assert appointment.late_new_patient is True and appointment.test_to_arrange is True
    assert len(events_of(world.core.log, EventType.POLICY_WARNING_ACKNOWLEDGED)) == 1


def test_the_stub_follows_a_named_time_and_the_first_one(world, chat):
    """The plain sentences of the scripted patients, which do not depend on the lettered menu."""
    appointment = world.demo_appointment(SlotType.NEW_CONSULT)
    conversation = world.start(appointment)
    chat.open(conversation)

    # Naming a time while asking for times lists it. It does not choose it.
    (listing,) = chat.say(
        conversation, "I can only come late in the day. Is 15:40 on the same day free?"
    )
    assert "D) Wednesday 9 December at 15:40" in listing
    assert world.slot_of(appointment).start == at(CLINIC_DAY, 10, 40)

    # A time that is not on the list is not booked.
    assert chat.say(conversation, "16:45 please.") == ["Please choose one of the times listed."]

    # A listed time chooses it, and the late one still shows the clinic's warning first.
    assert chat.say(conversation, "Yes, 15:40 please.") == [CARD]
    (again,) = chat.tap(conversation, "show_earlier")
    assert "A) Wednesday 9 December at 11:20" in again

    # The breathing test moves with the visit, and its preparation text follows.
    done, prep = chat.say(conversation, "The first one, please.")
    assert done == (
        "Done. You are now booked for Wednesday 9 December at 11:20. "
        "Your breathing test is on Wednesday 9 December at 11:40."
    )
    assert prep == world.core.texts.prep(SlotType.SPIROMETRY, conversation.language)
    assert appointment.late_new_patient is False and appointment.test_to_arrange is False


def test_video_is_offered_only_where_the_clinic_allows_it(world, chat):
    follow_up = world.demo_appointment(SlotType.FOLLOW_UP)
    breathing_test = world.demo_appointment(SlotType.SPIROMETRY)
    video_chat, in_person_chat = world.start(follow_up), world.start(breathing_test)

    (with_video,) = chat.open(video_chat)
    (without_video,) = chat.open(in_person_chat)
    (converted,) = chat.say(video_chat, "3")
    (refused,) = chat.say(in_person_chat, "video")

    assert "video" in with_video and "video" not in without_video
    assert converted.startswith("Done.") and follow_up.modality is Modality.VIDEO
    assert refused.startswith("This appointment has to be in person.")
    assert breathing_test.modality is Modality.IN_PERSON


def test_video_is_not_offered_for_a_follow_up_too_long_after_the_earlier_visit(world, chat):
    too_late = next(
        a for a in world.core.appointments.all() if world.core.scheduling.why_not_video(a.id)
        and a.type is SlotType.FOLLOW_UP
    )
    conversation = world.start(too_late)

    (summary,) = chat.open(conversation)
    (refused,) = chat.say(conversation, "Can this be a video call instead?")

    assert "follow-up visit" in summary and "video" not in summary
    assert refused.startswith("This appointment has to be in person.")
    assert too_late.modality is Modality.IN_PERSON
    assert conversation.status is ConversationStatus.ACTIVE and conversation.result is None


def test_someone_writing_for_the_patient_cannot_move_the_visit(world, chat):
    appointment = world.demo_appointment(SlotType.FOLLOW_UP)
    before = (appointment.slot_id, appointment.modality)
    conversation = world.start(appointment)
    chat.open(conversation)

    passed_on, listed = chat.say(conversation, "I am his daughter. He needs another time.")
    (refused,) = chat.say(conversation, "He agreed. The first one, please.")
    (no_video,) = chat.say(conversation, "Then make it a video visit.")

    assert "passed it to the clinic team" in passed_on and "A)" in listed
    assert refused == no_video == HELD
    assert (appointment.slot_id, appointment.modality) == before
    assert conversation.status is ConversationStatus.ACTIVE and conversation.result is None
    (escalation,) = world.core.escalations.open()
    assert escalation.category == "THIRD_PARTY"

    # A coordinator looks, and the chat can move the visit again.
    world.core.coordinator.resolve(escalation.id, "RESOLVED", note="spoke to the patient")
    (done, *_) = chat.say(conversation, "The first one, please.")

    assert done.startswith("Done.") and appointment.slot_id != before[0]


# --- the buttons on the patient's screen --------------------------------------------


def buttons(world: World, conversation: Conversation) -> list[str]:
    return [reply["label"] for reply in world.core.engagement.suggested_replies(conversation.id)]


def press(world: World, chat: Chat, conversation: Conversation, label: str) -> list[str]:
    """Send what the button with this label sends: its text, as an ordinary message."""
    replies = world.core.engagement.suggested_replies(conversation.id)
    (reply,) = [reply for reply in replies if reply["label"] == label]
    return chat.say(conversation, reply["text"])


def test_a_pressed_time_books_that_day_and_time(world, chat):
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    conversation = world.start(appointment)
    chat.open(conversation)
    assert buttons(world, conversation) == ["Confirm my visit", "I need another time"]

    (listing,) = press(world, chat, conversation, "I need another time")
    times = buttons(world, conversation)
    # Every listed time is a button, in the order of the list.
    assert len(times) > 1
    assert all(f"{'ABCD'[index]}) {time}" in listing for index, time in enumerate(times))

    done, _prep = press(world, chat, conversation, times[1])

    assert done == f"Done. You are now booked for {times[1]}."
    assert f"{world.slot_of(appointment).start:%H:%M}" == times[1][-5:]
    assert conversation.outcome is Outcome.RESCHEDULED
    assert buttons(world, conversation) == []  # the conversation has ended


def test_a_pressed_late_time_still_shows_the_clinics_warning_first(world, chat):
    appointment = world.demo_appointment(SlotType.NEW_CONSULT)
    conversation = world.start(appointment)
    chat.open(conversation)
    chat.say(conversation, "I can only come late in the day.")
    late = buttons(world, conversation)[-1]
    assert late == "Wednesday 9 December at 15:40"

    assert press(world, chat, conversation, late) == [CARD]
    assert buttons(world, conversation) == []  # the card's own two buttons are the answer now
    assert world.slot_of(appointment).start == at(CLINIC_DAY, 10, 40)

    # "Show me earlier times" lists the times again, and they are the buttons again.
    (again,) = chat.tap(conversation, "show_earlier")
    earlier = buttons(world, conversation)
    assert f"A) {earlier[0]}" in again and earlier[-1] == late

    done, _prep = press(world, chat, conversation, earlier[0])
    assert done.startswith(f"Done. You are now booked for {earlier[0]}.")
    assert appointment.late_new_patient is False


def test_the_pressed_answers_confirm_change_to_video_and_answer_an_offer(world, chat):
    breathing_test = world.demo_appointment(SlotType.SPIROMETRY)
    follow_up = world.demo_appointment(SlotType.FOLLOW_UP)
    confirming, by_video = world.start(breathing_test), world.start(follow_up)
    chat.open(confirming)
    chat.open(by_video)

    confirmed, _prep = press(world, chat, confirming, "Confirm my visit")
    (converted,) = press(world, chat, by_video, "Change to a video visit")

    assert confirmed.startswith("Confirmed.")
    assert breathing_test.status is AppointmentStatus.CONFIRMED
    assert converted.startswith("Done.") and follow_up.modality is Modality.VIDEO

    # Two freed slots, two waitlist patients: one takes the time and one passes.
    answers = {}
    for hour, minute, label in ((11, 0, "Yes, I will take it"), (13, 20, "No, thank you")):
        mover = world.start_verified(world.appointment_at(SlotType.FOLLOW_UP, hour, minute))
        offer = world.backfill_conversation_for(world.moves_to_the_first_alternative(mover))
        chat.open(offer)
        assert buttons(world, offer) == ["Yes, I will take it", "No, thank you"]
        (answers[label],) = press(world, chat, offer, label)
        assert buttons(world, offer) == []

    assert answers["Yes, I will take it"].startswith("Done. You are booked for")
    assert answers["No, thank you"] == "No problem. You stay on the waitlist."
