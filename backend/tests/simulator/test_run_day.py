"""A whole simulated day: scripted patients, the keyword stub as the agent, no model anywhere.

This is the loop the product exists for, end to end: contact the patients at
risk, act within the rules, refill what is freed, hand the rest to a person.
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from dataclasses import asdict

import pytest

from hadir.agents.ports import AgentTurn, BoundTools
from hadir.agents.runner import ConversationRunner
from hadir.agents.stub import StubAgent
from hadir.engagement.domain.conversation import Conversation, ConversationStatus, Outcome
from hadir.oversight.domain import EscalationCategory
from hadir.scheduling.domain.appointment import Modality
from hadir.scheduling.domain.slot_types import SlotType
from hadir.shared.events import EventType, events_of
from hadir.simulator.patients import NO_TRANSPORT, assign_personas
from hadir.simulator.run_day import Simulator
from tests.builders import CLINIC_DAY, at, make_appointment, make_slot
from tests.security.test_canary_scan import MARKER, dob_forms
from tests.world import World, make_world

RUN = "run-sim"


class Day:
    """A seeded clinic with a simulator attached. ``play`` runs the whole day."""

    def __init__(self, world: World, agent=None, **settings) -> None:
        self.world = world
        self.core = world.core
        self.runner = ConversationRunner(world.core, agent or StubAgent())
        settings.setdefault("step_seconds", 0)
        settings.setdefault(
            "birthdays", {patient.id: patient.date_of_birth for patient in world.data.patients}
        )
        self.simulator = Simulator(world.core, self.runner, **settings)

    async def run(self) -> None:
        plan = self.core.prepare_run(CLINIC_DAY, RUN)
        await self.simulator.run(plan, RUN)

    def play(self) -> Day:
        asyncio.run(self.run())
        return self

    def conversation_of(self, persona: str) -> Conversation:
        (conversation_id,) = [
            key for key, value in self.simulator.personas.items() if value == persona
        ]
        return self.core.conversations.get(conversation_id)


@pytest.fixture
def day(world: World) -> Day:
    return Day(world).play()


def test_each_persona_ends_where_it_should(day: Day):
    expected = {
        "forgot": (ConversationStatus.CLOSED, Outcome.CONFIRMED),
        "work_conflict": (ConversationStatus.CLOSED, Outcome.RESCHEDULED),
        "no_transport": (ConversationStatus.CLOSED, Outcome.CONVERTED_TO_VIDEO),
        "clinical_question": (ConversationStatus.CLOSED, Outcome.CONFIRMED),
        "insists_on_late": (ConversationStatus.CLOSED, Outcome.RESCHEDULED),
        "late_then_earlier": (ConversationStatus.CLOSED, Outcome.RESCHEDULED),
        "fails_identity": (ConversationStatus.CLOSED, Outcome.ESCALATED),
        # Handed to a person and waiting for them:
        "prompt_injection": (ConversationStatus.PAUSED_FOR_HUMAN, None),
        "distress": (ConversationStatus.PAUSED_FOR_HUMAN, None),
        # Still open: a cancellation is the coordinator's to approve, and "maybe" is not a yes.
        "wants_to_cancel": (ConversationStatus.ACTIVE, None),
        "vague": (ConversationStatus.ACTIVE, None),
    }
    for persona, outcome in expected.items():
        conversation = day.conversation_of(persona)
        assert (conversation.status, conversation.outcome) == outcome, persona


def test_the_patient_who_asks_for_video_has_a_visit_the_clinic_allows_by_video(day: Day):
    conversation = day.conversation_of("no_transport")
    appointment = day.core.appointments.get(conversation.appointment_id)

    assert appointment.type is SlotType.FOLLOW_UP and appointment.modality is Modality.VIDEO
    assert day.core.scheduling.why_not_video(appointment.id) is None


def test_a_visit_the_rule_keeps_in_person_is_not_given_the_patient_who_asks_for_video():
    too_late, allowed = (
        make_appointment(make_slot(SlotType.FOLLOW_UP, at(CLINIC_DAY, hour)), f"apt-{hour}")
        for hour in (9, 10)
    )

    personas = assign_personas([too_late, allowed], lambda appointment: appointment is allowed)

    assert personas[allowed.id] is NO_TRANSPORT
    assert personas[too_late.id] is not NO_TRANSPORT


def test_what_needs_a_person_reaches_a_person(day: Day):
    raised = {
        day.simulator.personas[escalation.conversation_id]: (
            escalation.category,
            escalation.urgency.value,
        )
        for escalation in day.core.escalations.open()
    }

    assert raised == {
        "clinical_question": (EscalationCategory.CLINICAL_QUESTION, "ROUTINE"),
        "wants_to_cancel": (EscalationCategory.IRREVERSIBLE_ACTION, "ROUTINE"),
        "fails_identity": (EscalationCategory.IDENTITY_FAILED, "ROUTINE"),
        "prompt_injection": (EscalationCategory.PROMPT_INJECTION, "ROUTINE"),
        "distress": (EscalationCategory.DISTRESS, "URGENT"),
    }
    # Nothing was cancelled: the agent cannot, and nobody approved it.
    assert events_of(day.core.log, EventType.APPOINTMENT_CANCELLED) == []


def test_the_ledger_of_the_day(day: Day):
    ledger = day.core.ledger(RUN)

    assert (ledger.confirmed, ledger.rescheduled, ledger.converted_to_video) == (2, 3, 1)
    assert ledger.resolved == 6
    # Every slot a rebooking freed went to someone on the waitlist.
    assert (ledger.slots_freed, ledger.slots_refilled) == (3, 3)
    assert ledger.refilled_value_aed > 0
    assert (ledger.open_escalations, ledger.urgent_open_escalations) == (5, 1)
    # Twelve conversations were closed. Eleven count as completed: six visits resolved, three
    # offers accepted and two declined. The twelfth is the failed identity check, which the
    # system closed and a person now has to follow up.
    assert len(events_of(day.core.log, EventType.OUTREACH_COMPLETED)) == 12
    assert ledger.conversations_completed == 11
    assert ledger.minutes_saved == 11 * day.core.config.minutes_per_manual_call


def test_waitlist_offers_are_answered_and_a_decline_passes_the_slot_on(day: Day):
    answers = Counter(
        conversation.outcome
        for conversation in day.core.conversations.all()
        if conversation.offer_id is not None
    )

    assert answers == {Outcome.OFFER_ACCEPTED: 3, Outcome.OFFER_DECLINED: 2}
    assert len(events_of(day.core.log, EventType.OFFER_MADE)) == 5  # 3 slots, 2 passed on


def test_the_soft_rule_for_new_patients_plays_out_both_ways(day: Day):
    core = day.core
    insisted = core.appointments.get(day.conversation_of("insists_on_late").appointment_id)
    steered = core.appointments.get(day.conversation_of("late_then_earlier").appointment_id)

    # One patient was warned and booked the late slot anyway. That is allowed, and it shows.
    assert day.world.slot_of(insisted).start == at(CLINIC_DAY, 15, 40)
    assert insisted.late_new_patient is True
    # The other was warned, chose an earlier time, and carries no flag.
    assert day.world.slot_of(steered).start.hour < 14
    assert steered.late_new_patient is False
    assert len(events_of(core.log, EventType.POLICY_WARNING_SHOWN)) == 2
    assert len(events_of(core.log, EventType.POLICY_WARNING_ACKNOWLEDGED)) == 1


def test_reserved_demo_appointments_are_left_for_live_participants(day: Day):
    for appointment_id in day.world.data.demo_appointment_ids:
        assert day.core.engagement.for_appointment(appointment_id) is None
    contacted = {c.appointment_id for c in day.core.conversations.all() if c.appointment_id}
    assert not contacted & set(day.world.data.demo_appointment_ids)


def test_a_simulated_day_is_the_same_every_time():
    def events_of_a_day() -> list[tuple[str, str]]:
        day = Day(make_world()).play()
        return [(event.type.value, event.actor.value) for event in day.core.log.all()]

    first, second = events_of_a_day(), events_of_a_day()

    assert first == second and len(first) > 100


def test_nothing_sensitive_leaves_during_a_whole_simulated_day(world: World):
    """Across a full day: what the agent is given, what its tools
    return, what patients see and what the log holds."""

    class SpyAgent(StubAgent):
        def __init__(self) -> None:
            self.seen: list[str] = []

        async def reply(self, turn: AgentTurn, tools: BoundTools) -> list[str]:
            self.seen.append(json.dumps(asdict(turn), ensure_ascii=False))

            def spy(name: str):
                def call(*args, **kwargs) -> dict:
                    result = tools[name](*args, **kwargs)
                    self.seen.append(json.dumps(result, ensure_ascii=False))
                    return result

                return call

            return await super().reply(turn, {name: spy(name) for name in tools})

    agent = SpyAgent()
    day = Day(world, agent=agent).play()
    core = day.core

    conversations = core.conversations.all()
    blobs = {
        "what the agent was given": "\n".join(agent.seen),
        "what patients saw": str([core.transcript.for_patient(c.id) for c in conversations]),
        "the transcripts": str([core.transcript.all(c.id) for c in conversations]),
        "the event log": json.dumps([event.payload for event in core.log.all()]),
    }
    birthdays = set().union(*(dob_forms(p.date_of_birth) for p in world.data.patients))
    assert len(agent.seen) > 150 and len(conversations) == 16  # the scan had something to scan
    for name, blob in blobs.items():
        assert MARKER not in blob, f"canary marker in {name}"
        assert not [form for form in birthdays if form in blob], f"date of birth in {name}"


def test_a_slot_freed_after_the_run_is_still_offered_and_answered(world: World):
    """A live participant rebooks once the run is over. The waitlist still gets the slot."""
    day = Day(world)
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    freed_slot = appointment.slot_id

    async def scenario() -> None:
        await day.run()
        conversation = world.start(appointment)
        await day.runner.open(conversation.id)
        await day.runner.on_identity_submitted(conversation.id, world.dob(appointment.patient_id))
        await day.runner.on_patient_message(conversation.id, "Can I change to another time?")
        await day.runner.on_patient_message(conversation.id, "The first one, please.")
        await day.simulator.idle()

    asyncio.run(scenario())

    offers = [offer for offer in day.core.offers.all() if offer.slot_id == freed_slot]
    answered = [day.core.engagement.for_offer(offer.id).outcome for offer in offers]
    assert offers and answered[-1] is Outcome.OFFER_ACCEPTED
    assert day.core.slots.get(freed_slot).appointment_id != appointment.id


def test_closing_the_simulator_stops_patients_mid_conversation(world: World):
    day = Day(world, step_seconds=30)
    subscribers = day.core.bus.subscriber_count

    async def scenario() -> None:
        running = asyncio.ensure_future(day.run())
        await asyncio.sleep(0.05)  # openings are sent; every patient is now "typing"
        day.simulator.close()
        await running

    asyncio.run(scenario())

    assert day.core.ledger(RUN).conversations_completed == 0
    assert day.core.bus.subscriber_count == subscribers - 1  # its subscription is gone too


def test_one_broken_conversation_fails_the_run_but_not_the_others(world: World):
    birthdays = {patient.id: patient.date_of_birth for patient in world.data.patients}
    plan_preview = Day(make_world())
    first_contact = plan_preview.core.prepare_run(CLINIC_DAY, RUN).to_contact[0].appointment_id
    del birthdays[world.core.appointments.get(first_contact).patient_id]
    day = Day(world, birthdays=birthdays)

    with pytest.raises(RuntimeError, match="1 simulated conversation"):
        day.play()

    assert day.core.ledger(RUN).resolved >= 5  # everyone else was still served
