"""The clinic's chat speaks only the languages the clinic has set: English, for now.

A patient's record keeps the language they prefer. Whether the chat may use it
is the clinic's setting, so a second language is switched on in one place, once
the clinic's texts in that language have been reviewed.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from hadir.agents.runner import ConversationRunner
from hadir.agents.scripted import ScriptedAgent, say
from hadir.config import ClinicConfig
from hadir.engagement.domain.conversation import Purpose
from hadir.scheduling.domain.slot_types import SlotType
from tests.world import World, make_world


def recorded_as_arabic(world: World, patient_id: str) -> None:
    record = next(patient for patient in world.data.patients if patient.id == patient_id)
    world.core.directory.add(replace(record, preferred_language="ar"))
    assert world.core.directory.preferred_language(patient_id) == "ar"


def start_with_an_arabic_speaker(world: World):
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    recorded_as_arabic(world, appointment.patient_id)
    return world.start(appointment)


def patient_sends(world: World, conversation_id: str, text: str) -> list[str]:
    runner = ConversationRunner(world.core, ScriptedAgent([say("should never be sent")]))
    sent = asyncio.run(runner.on_patient_message(conversation_id, text))
    return [message.text for message in sent]


def test_the_clinic_speaks_english_only_until_it_adds_a_language():
    english_only = ClinicConfig()
    assert english_only.languages == ("en",)
    assert english_only.chat_language("ar") == "en"
    assert english_only.chat_language("en") == "en"

    with_arabic = ClinicConfig(languages=("en", "ar"))
    assert with_arabic.chat_language("ar") == "ar"
    assert with_arabic.chat_language("en") == "en"
    assert with_arabic.chat_language("fr") == "en"  # the first language is the fallback


def test_a_clinic_must_speak_at_least_one_language():
    with pytest.raises(ValueError, match="at least one language"):
        ClinicConfig(languages=())


def test_a_patient_recorded_as_an_arabic_speaker_is_written_to_in_english(world: World):
    conversation = start_with_an_arabic_speaker(world)

    assert conversation.language == "en"
    # What the agent is told, before and after the identity check.
    assert world.core.outreach_tools.get_context(conversation.id)["language"] == "en"
    world.verify(conversation)
    assert world.core.outreach_tools.get_context(conversation.id)["language"] == "en"


@pytest.mark.parametrize("distress", ["I can't breathe properly today", "لا أستطيع التنفس"])
def test_the_clinics_own_texts_go_out_in_english(world: World, distress: str):
    texts = world.core.texts
    conversation = start_with_an_arabic_speaker(world)

    # The guard still reads Arabic. The clinic's answer is in the clinic's language.
    assert patient_sends(world, conversation.id, distress) == [texts.urgent_help("en")]
    assert patient_sends(world, conversation.id, "Hello?") == [texts.holding("en")]
    assert texts.urgent_help("en") != texts.urgent_help("ar")


def test_a_waitlist_conversation_follows_the_same_setting(world: World):
    for entry in world.data.waitlist:
        recorded_as_arabic(world, entry.patient_id)
    leaving = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))

    backfill = world.backfill_conversation_for(world.moves_to_the_first_alternative(leaving))

    assert backfill.purpose is Purpose.BACKFILL
    assert world.core.directory.preferred_language(backfill.patient_id) == "ar"
    assert backfill.language == "en"
    assert world.core.backfill_tools.get_context(backfill.id)["language"] == "en"


def test_a_clinic_that_has_added_arabic_speaks_it_to_those_who_prefer_it():
    world = make_world(ClinicConfig(languages=("en", "ar")))
    texts = world.core.texts
    conversation = start_with_an_arabic_speaker(world)

    assert conversation.language == "ar"
    assert world.core.outreach_tools.get_context(conversation.id)["language"] == "ar"
    assert patient_sends(world, conversation.id, "لا أستطيع التنفس") == [texts.urgent_help("ar")]

    other = next(
        appointment
        for appointment in world.core.appointments.all()
        if world.core.directory.preferred_language(appointment.patient_id) == "en"
    )
    assert world.start(other).language == "en"
