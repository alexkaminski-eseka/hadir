"""Pausing a simulated day: the patients wait where they are and go on after the resume.

Scripted patients and the keyword stub, so nothing here calls a model. A patient
"asked what to do next" stands in for a call to a model that plays one.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict

import pytest

from hadir.engagement.domain.conversation import Outcome
from hadir.engagement.domain.transcript import Role
from hadir.scheduling.domain.slot_types import SlotType
from hadir.shared.events import EventType, events_of
from hadir.simulator.patients import Action, Persona, ScriptedPatient, Seen
from tests.simulator.test_model_patient import endings
from tests.simulator.test_run_day import RUN, Day
from tests.world import World, make_world

ENTRY_POINTS = ("open", "on_patient_message", "on_identity_submitted", "on_acknowledgement")


class Watched:
    """A day whose simulated patients are watched.

    ``did`` is everything that went into the turn pipeline, noted as it started.
    ``asked`` counts how often a patient was asked what to do next.

    ``pause_at`` pauses the day at the moment the n-th thing starts, so that one is
    in flight. ``pause_when_asked`` pauses it when the n-th patient has just decided
    what to do, so that it is not done yet.
    """

    def __init__(
        self,
        world: World,
        pause_at: tuple[int, ...] = (),
        pause_when_asked: int | None = None,
        **settings,
    ) -> None:
        self.did: list[str] = []
        self.asked = 0
        self.pauses = 0
        self.held_at_a_pause = 0  # pauses at which the day was found waiting, not over
        self.did_before_the_pause: list[str] = []
        self._pause_at = pause_at
        self._pause_when_asked = pause_when_asked
        self.day = Day(world, patients=self._patient, **settings)
        self.core = self.day.core
        self.simulator = self.day.simulator
        for name in ENTRY_POINTS:
            setattr(self.day.runner, name, self._noted(name, getattr(self.day.runner, name)))

    def _pause(self) -> None:
        self.pauses += 1
        self.did_before_the_pause = list(self.did)
        self.simulator.pause()

    def _noted(self, name: str, entry_point):
        def enter(conversation_id: str, *args):
            self.did.append(f"{name} {conversation_id}")
            if len(self.did) in self._pause_at:
                self._pause()
            return entry_point(conversation_id, *args)

        return enter

    def _patient(self, persona: Persona) -> ScriptedPatient:
        watched = self

        class Asked(ScriptedPatient):
            def next_action(self, seen: Seen) -> Action | None:
                watched.asked += 1
                if watched.asked == watched._pause_when_asked:
                    watched._pause()
                return super().next_action(seen)

        return Asked(persona)

    def activity(self) -> tuple[int, int, int, int]:
        said = sum(len(self.core.transcript.all(c.id)) for c in self.core.conversations.all())
        return len(self.did), self.asked, len(self.core.log.all()), said

    def events(self) -> list[tuple[str, str]]:
        return [(event.type.value, event.actor.value) for event in self.core.log.all()]

    async def settle(self) -> None:
        """Let everything that can still happen, happen: wait until the day stands still."""
        seen, quiet = self.activity(), 0
        while quiet < 100:
            await asyncio.sleep(0)
            now = self.activity()
            seen, quiet = now, (quiet + 1 if now == seen else 0)

    async def resume_each_pause(self) -> None:
        """Play the day to its end, resuming it every time it pauses itself."""
        running = asyncio.ensure_future(self.day.run())
        for _ in range(len(self._pause_at) + (self._pause_when_asked is not None)):
            await self.settle()
            self.held_at_a_pause += not running.done()
            self.simulator.resume()
        await running


def played(pause_at: tuple[int, ...] = (), pause_when_asked: int | None = None) -> Watched:
    watched = Watched(make_world(), pause_at=pause_at, pause_when_asked=pause_when_asked)
    asyncio.run(watched.resume_each_pause())
    return watched


@pytest.fixture(scope="module")
def unpaused() -> Watched:
    return played()


def same_day(one: Watched, other: Watched) -> bool:
    """The same ledger, every conversation ended the same way, and the same events in
    the same order."""
    return (
        asdict(one.core.ledger(RUN)) == asdict(other.core.ledger(RUN))
        and endings(one.day) == endings(other.day)
        and one.events() == other.events()
    )


# --- while it is paused -----------------------------------------------------------


def test_while_a_day_is_paused_no_simulated_patient_does_anything(world: World):
    watched = Watched(world, pause_at=(12,))

    async def scenario() -> None:
        running = asyncio.ensure_future(watched.day.run())
        await watched.settle()
        # Paused as the twelfth thing started. That one went on to its end.
        still = watched.activity()
        assert (len(watched.did), watched.pauses) == (12, 1)

        for _ in range(500):  # a long pause, as the event loop counts it
            await asyncio.sleep(0)
        # No message, no form, no card, no opening, and no patient asked what comes next.
        assert watched.activity() == still
        assert not running.done()

        watched.simulator.resume()
        await running

    asyncio.run(scenario())

    assert len(watched.did) > 40 and len(watched.core.conversations.all()) == 16


def test_a_turn_in_flight_finishes_and_no_other_conversation_is_opened(world: World):
    watched = Watched(world, pause_at=(1,))  # as the first opening starts
    transcript = world.core.transcript

    async def scenario() -> None:
        running = asyncio.ensure_future(watched.day.run())
        await watched.settle()

        conversations = world.core.conversations.all()
        opened = [c for c in conversations if transcript.all(c.id)]
        # Every contact has a conversation, and only the one that had started was opened.
        assert len(conversations) == 11 and len(opened) == 1
        assert [message.role for message in transcript.all(opened[0].id)] == [Role.AGENT]
        # Its patient has read nothing yet: nobody was asked what to do next.
        assert (watched.did, watched.asked) == ([f"open {opened[0].id}"], 0)

        watched.simulator.resume()
        await running

    asyncio.run(scenario())

    assert len(world.core.conversations.all()) == 16


def test_what_a_patient_had_decided_to_do_is_done_only_after_the_resume(world: World):
    """The pause comes after a patient has chosen an answer and before it is sent."""
    watched = Watched(world, pause_when_asked=3)

    async def scenario() -> None:
        running = asyncio.ensure_future(watched.day.run())
        await watched.settle()

        assert (watched.asked, watched.pauses) == (3, 1)
        assert watched.did == watched.did_before_the_pause  # the answer has not gone in
        assert not running.done()

        watched.simulator.resume()
        await running

    asyncio.run(scenario())

    assert len(watched.did) > len(watched.did_before_the_pause)
    assert len(world.core.conversations.all()) == 16


def test_an_offer_made_while_the_day_is_paused_is_answered_after_the_resume(world: World):
    """A live participant rebooks during the pause. The agent answers them as usual, and
    the simulated waitlist patient who is offered their slot waits for the resume."""
    watched = Watched(world, pause_at=(1,))
    day, core = watched.day, world.core
    appointment = world.demo_appointment(SlotType.SPIROMETRY)
    freed_slot = appointment.slot_id

    async def scenario() -> None:
        running = asyncio.ensure_future(day.run())
        await watched.settle()

        live = world.start(appointment)
        await day.runner.open(live.id)
        await day.runner.on_identity_submitted(live.id, world.dob(appointment.patient_id))
        await day.runner.on_patient_message(live.id, "Can I change to another time?")
        moved = await day.runner.on_patient_message(live.id, "The first one, please.")
        await watched.settle()

        # The agent answered the live participant as it always does.
        assert moved[0].text.startswith("Done.") and live.outcome is Outcome.RESCHEDULED
        (offer,) = [offer for offer in core.offers.all() if offer.slot_id == freed_slot]
        offered = core.engagement.for_offer(offer.id)
        # The offer is out and marked as a simulated patient's, and nobody has opened it.
        assert day.simulator.personas[offered.id] == "waitlist_accepts"
        assert core.transcript.all(offered.id) == [] and offered.outcome is None
        assert not running.done()

        watched.simulator.resume()
        await running
        assert offered.outcome is Outcome.OFFER_ACCEPTED

    asyncio.run(scenario())

    assert core.slots.get(freed_slot).appointment_id not in (None, appointment.id)


# --- after the resume -------------------------------------------------------------


def test_a_day_paused_at_any_moment_ends_as_a_day_that_was_not(unpaused: Watched):
    """One day for every moment at which a simulated patient does something."""
    moments = range(1, len(unpaused.did) + 1)
    assert len(moments) > 40

    for moment in moments:
        paused = played((moment,))

        # It stood still until it was resumed, and then went on to the same end.
        assert (paused.pauses, paused.held_at_a_pause) == (1, 1), moment
        assert same_day(paused, unpaused), moment


def test_a_day_paused_between_a_decision_and_its_answer_ends_the_same(unpaused: Watched):
    for asked in (1, 2, 9, 30, unpaused.asked - 1):
        paused = played(pause_when_asked=asked)

        assert (paused.pauses, paused.held_at_a_pause) == (1, 1), asked
        assert same_day(paused, unpaused), asked


def test_a_day_can_be_paused_more_than_once(unpaused: Watched):
    paused = played((3, 19, 40))

    assert (paused.pauses, paused.held_at_a_pause) == (3, 3)
    assert same_day(paused, unpaused)


def test_a_day_that_ends_at_the_moment_it_is_paused_is_over_and_not_held(unpaused: Watched):
    """The last patient stops replying just as the pause comes. Nothing is left to hold,
    so the run comes back without a resume."""
    watched = Watched(make_world(), pause_when_asked=unpaused.asked)

    asyncio.run(watched.day.run())

    assert watched.pauses == 1
    assert same_day(watched, unpaused)


def test_the_ledger_of_a_paused_day_is_the_ledger_of_the_day(unpaused: Watched):
    """The figures the console shows, spelled out for one paused day."""
    ledger = played((20,)).core.ledger(RUN)

    assert (ledger.confirmed, ledger.rescheduled, ledger.converted_to_video) == (2, 3, 1)
    assert (ledger.slots_freed, ledger.slots_refilled) == (3, 3)
    assert ledger.conversations_completed == 11
    assert ledger == unpaused.core.ledger(RUN)


def test_pausing_twice_and_resuming_twice_is_the_same_as_once(world: World, unpaused: Watched):
    watched = Watched(world, pause_at=(5,))

    async def scenario() -> None:
        running = asyncio.ensure_future(watched.day.run())
        await watched.settle()
        watched.simulator.pause()  # already paused
        await watched.settle()
        assert not running.done()

        watched.simulator.resume()
        watched.simulator.resume()  # already going
        await running

    asyncio.run(scenario())

    assert same_day(watched, unpaused)


def test_a_day_that_was_never_paused_is_not_changed_by_a_resume(world: World, unpaused: Watched):
    watched = Watched(world)
    watched.simulator.resume()

    asyncio.run(watched.day.run())

    assert same_day(watched, unpaused)


# --- stopping while paused ----------------------------------------------------------


def test_closing_a_paused_simulator_leaves_no_patient_waiting(world: World):
    watched = Watched(world, pause_at=(9,))

    async def scenario() -> None:
        running = asyncio.ensure_future(watched.day.run())
        await watched.settle()
        assert not running.done()

        watched.simulator.close()
        await running  # the run comes back: nothing waits for a resume that never comes
        await asyncio.sleep(0)
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(scenario())

    assert len(watched.did) == 9
    assert events_of(world.core.log, EventType.OUTREACH_COMPLETED) == []


# --- who plays, from now on ---------------------------------------------------------


def test_the_patients_of_a_simulator_can_be_changed_before_a_run(world: World):
    made: list[str] = []

    def other_patients(persona: Persona) -> ScriptedPatient:
        made.append(persona.key)
        return ScriptedPatient(persona)

    day = Day(world)
    day.simulator.cast(other_patients)
    day.play()

    assert len(made) == 16 and len(endings(day)) == 16


def test_patients_that_cannot_be_made_fail_the_run(world: World, caplog):
    def no_patients(persona: Persona) -> ScriptedPatient:
        raise RuntimeError("no model client here: secret detail")

    day = Day(world, patients=no_patients)

    with pytest.raises(RuntimeError, match="11 simulated conversation"):
        day.play()
    assert "RuntimeError" in caplog.text and "secret detail" not in caplog.text
