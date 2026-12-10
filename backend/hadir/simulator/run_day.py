"""Run-day: the conversations of a run, with simulated patients on the other end.

``Simulator.run`` is the ``start_run`` hook of the API. It starts an outreach
conversation for every appointment the planner chose, and lets a simulated
patient answer through the same turn pipeline a real patient's messages take.

Who plays a patient is a setting: the scripted patients by default, or a model
that is given each persona's brief (``patients=``).

Reserved demo appointments are never contacted here. They belong to the people
who join live.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import random
from collections.abc import Callable, Coroutine, Mapping, Sequence
from datetime import date
from typing import Any

from hadir.agents.planning import RunPlan
from hadir.agents.runner import ConversationRunner
from hadir.core import Core
from hadir.engagement.domain.transcript import Message
from hadir.shared.errors import DomainError
from hadir.shared.events import Event, EventType
from hadir.simulator.patients import (
    EVERYONE_ELSE,
    WAITLIST_PERSONAS,
    Action,
    AnswerIdentityForm,
    Patient,
    Persona,
    Say,
    ScriptedPatient,
    Seen,
    Tap,
    assign_personas,
)

logger = logging.getLogger(__name__)

A_WRONG_DATE_OF_BIRTH = date(1900, 1, 1)


class Simulator:
    def __init__(
        self,
        core: Core,
        runner: ConversationRunner,
        *,
        birthdays: Mapping[str, date],
        step_seconds: float = 1.5,
        concurrency: int = 4,
        max_actions: int = 12,
        seed: int = 20261209,
        patients: Callable[[Persona], Patient] = ScriptedPatient,
        everyone_else: Sequence[Persona] = EVERYONE_ELSE,
        answering: Callable[[str, str], None] | None = None,
    ) -> None:
        """``birthdays`` is what each simulated patient knows about themself.

        It comes from the seed, not from the patient directory, which can check a
        date of birth but never gives one out. It is used to fill in the identity
        form and goes nowhere else: whoever plays the patient is not given it.

        ``patients`` makes the patient for a persona: scripted, or played by a model.
        ``everyone_else`` is the order in which the personas that fit any visit are
        handed out. It is fixed, so a run is the same every time.
        ``answering`` is told each conversation a simulated patient takes, and which
        persona. The app notes it, so the conversation stays marked as simulated.
        """
        self._core = core
        self._runner = runner
        self._birthdays = dict(birthdays)
        self._step = step_seconds
        self._concurrency = concurrency
        self._max_actions = max_actions
        self._patients = patients
        self._everyone_else = tuple(everyone_else)
        self._answering = answering
        self._pace = random.Random(seed)  # noqa: S311 - pacing only, not security
        self._tasks: set[asyncio.Task[None]] = set()
        # While the simulator is paused: what its patients wait for. None when it is going.
        self._resumed: asyncio.Event | None = None
        self._offers = 0
        self._failures = 0
        self.personas: dict[str, str] = {}  # conversation id -> persona key, for the console
        # Waitlist offers can come at any time, including from a live participant's
        # rebooking after the run, so this subscription lasts until close().
        core.bus.subscribe(self._on_offer_made, EventType.OFFER_MADE)

    async def run(self, plan: RunPlan, run_id: str) -> None:
        """Contact everyone in the plan. Returns when every conversation has finished,
        including the waitlist offers that the run set off."""
        core = self._core
        self._failures = 0
        contacts = [core.appointments.get(contact.appointment_id) for contact in plan.to_contact]
        personas = assign_personas(
            contacts,
            lambda appointment: core.scheduling.why_not_video(appointment.id) is None,
            self._everyone_else,
        )
        slots = asyncio.Semaphore(self._concurrency)
        for appointment in contacts:
            conversation = core.engagement.start_outreach(appointment.id, run_id)
            self._spawn(self._converse(conversation.id, personas[appointment.id], slots))
        await self.idle()
        if self._failures:
            raise RuntimeError(f"{self._failures} simulated conversation(s) failed")

    async def idle(self) -> None:
        """Wait until no simulated conversation is in flight. New ones may start meanwhile."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    def close(self) -> None:
        """Stop everything: used when the demo is reset or the app shuts down."""
        self._core.bus.unsubscribe(self._on_offer_made)
        for task in list(self._tasks):
            with contextlib.suppress(RuntimeError):  # its event loop has already gone
                task.cancel()

    def pause(self) -> None:
        """Hold every simulated patient where they are, until ``resume``.

        Nobody opens a conversation, is asked what to do next, or sends anything. A
        turn of the agent that has already started goes on to its end. A waitlist
        offer made meanwhile gets its patient, who waits like the others.
        """
        if self._resumed is None:
            self._resumed = asyncio.Event()

    def resume(self) -> None:
        """Let the simulated patients go on from where they were held."""
        if self._resumed is not None:
            self._resumed.set()
            self._resumed = None

    def cast(self, patients: Callable[[Persona], Patient]) -> None:
        """Change who plays the patients of the conversations that start from now on."""
        self._patients = patients

    # --- internals -----------------------------------------------------------

    async def _unless_paused(self) -> None:
        """Wait here while the simulator is paused. It costs nothing while it is going:
        there is no wait at all, so a day that is never paused plays as it always did."""
        while self._resumed is not None:
            await self._resumed.wait()

    def _on_offer_made(self, event: Event) -> None:
        """The bus is synchronous: start the waitlist patient's conversation and return."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return  # nothing is running (a script or a test driving the core directly)
        persona = WAITLIST_PERSONAS[self._offers % len(WAITLIST_PERSONAS)]
        self._offers += 1
        self._spawn(self._answer_offer(event.payload["offer_id"], persona))

    async def _answer_offer(self, offer_id: str, persona: Persona) -> None:
        conversation = self._core.engagement.for_offer(offer_id)
        if conversation is not None:
            await self._converse(conversation.id, persona)

    def _spawn(self, coroutine: Coroutine[Any, Any, None]) -> None:
        task = asyncio.get_running_loop().create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _converse(
        self, conversation_id: str, persona: Persona, slots: asyncio.Semaphore | None = None
    ) -> None:
        self.personas[conversation_id] = persona.key
        if self._answering is not None:
            self._answering(conversation_id, persona.key)
        try:
            # Made here, so patients that cannot be made count as a failed conversation.
            patient = self._patients(persona)
            if slots is None:
                await self._play(conversation_id, patient)
            else:
                async with slots:
                    await self._play(conversation_id, patient)
        except DomainError as error:
            # The conversation moved on without the patient (an offer expired, say).
            logger.info("simulated patient stopped in %s: %s", conversation_id, error.code)
        except Exception as error:  # noqa: BLE001 - counted, and reported by run()
            self._failures += 1
            logger.error(
                "simulated conversation %s failed: %s", conversation_id, type(error).__name__
            )

    async def _play(self, conversation_id: str, patient: Patient) -> None:
        core = self._core
        conversation = core.conversations.get(conversation_id)
        await self._unless_paused()  # no conversation is opened during a pause
        sent = await self._runner.open(conversation_id)
        for _ in range(self._max_actions):
            await self._unless_paused()  # nobody is asked what to do next, model or script
            card = core.patient.pending_card(conversation_id)
            seen = Seen(
                messages=tuple(message.text for message in sent),
                card=card["kind"] if card else None,
                status=conversation.status.value,
            )
            action = patient.next_action(seen)
            if inspect.isawaitable(action):  # a patient played by a model takes time to write
                action = await action
            if action is None:
                return
            await asyncio.sleep(self._step * self._pace.uniform(0.6, 1.4))
            await self._unless_paused()  # what was being typed is sent after the resume
            sent = await self._perform(conversation_id, conversation.patient_id, action)

    async def _perform(
        self, conversation_id: str, patient_id: str, action: Action
    ) -> list[Message]:
        runner = self._runner
        if isinstance(action, Say):
            return await runner.on_patient_message(conversation_id, action.text)
        if isinstance(action, Tap):
            return await runner.on_acknowledgement(conversation_id, action.choice)
        assert isinstance(action, AnswerIdentityForm)
        birthday = self._birthdays[patient_id] if action.correctly else A_WRONG_DATE_OF_BIRTH
        return await runner.on_identity_submitted(conversation_id, birthday)
