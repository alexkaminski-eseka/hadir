"""What the API needs to run: the core, the turn pipeline and two optional hooks."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import date

from hadir.agents.planning import RunPlan
from hadir.agents.runner import ConversationRunner
from hadir.core import Core


@dataclass
class AppState:
    core: Core
    runner: ConversationRunner
    clinic_date: date
    # Shown on the console, so a run answered by the stub is never mistaken for the LLM.
    agent_name: str = "scripted test agent"
    patients_played_by: str = "nobody"
    # Also shown: whether a judge model reads the messages, or the guard's rules alone.
    guard_name: str = "rules only (no judge model)"
    # The conversations of a planned run (the simulator). Run as a background task.
    start_run: Callable[[RunPlan, str], Awaitable[None]] | None = None
    # Hold the run's simulated patients and the clinic's clock, and let them go on.
    # Each is safe to call twice. ``run_is`` calls them: nothing else should.
    pause_run: Callable[[], None] | None = None
    resume_run: Callable[[], None] | None = None
    # Stops background work when the demo is reset or the app shuts down.
    shutdown: Callable[[], None] | None = None
    # Conversation id -> persona, for conversations a simulated patient is answering.
    personas: dict[str, str] = field(default_factory=dict)
    # Demo reset: build a fresh state (new clock, new core, same wiring).
    rebuild: Callable[[], AppState] | None = None
    last_run_id: str | None = None
    # Each appointment's slot when the run started. The simulated attendance compares
    # the day as it was with the day as the agent left it.
    slots_before: dict[str, str] = field(default_factory=dict)
    run_state: str = "IDLE"
    run_task: asyncio.Task[None] | None = None
    demo_joins: int = 0
    # One per open event stream, so a reset can tell each of them to finish.
    stream_wakers: set[asyncio.Event] = field(default_factory=set)
    # Who was chosen to play the patients of the next run: "scripted" or "model". It is
    # "off" when there is no simulator, and then there is nothing to choose.
    patients_choice: str = "off"
    # Each way to play them, in the order the console shows them, with the reason it
    # cannot be chosen here. None: it can.
    patients_choices: dict[str, str | None] = field(default_factory=dict)
    # Gives the simulator the patients of a choice. Returns what the console calls them.
    cast_patients: Callable[[str], str] | None = None

    def run_is(self, run_state: str) -> None:
        """Set the state of the run. A clinic kept in a file notes it there, so an app
        that starts again on that file knows there was a run and how it ended.

        A run that goes into PAUSED has its simulated patients and the clinic's clock
        held. However it leaves PAUSED, they are let go: a run that ends while it is
        paused must not leave the clock standing."""
        was_paused, paused = self.run_state == "PAUSED", run_state == "PAUSED"
        if paused and not was_paused and self.pause_run is not None:
            self.pause_run()
        if was_paused and not paused and self.resume_run is not None:
            self.resume_run()
        self.run_state = run_state
        if self.core.store is not None:
            noted = {"run_id": self.last_run_id, "state": run_state}
            self.core.store.note("run", json.dumps(noted))

    def choose_patients(self, choice: str) -> None:
        """Who plays the patients, as chosen in the app.

        Until a run has started, they are the patients of this clinic's run. A run
        keeps the patients it started with, and its console goes on naming them, so
        a choice made after that waits for the clinic of the next demo reset.
        """
        self.patients_choice = choice
        if self.last_run_id is None and self.cast_patients is not None:
            self.patients_played_by = self.cast_patients(choice)

    def note_guest(self, patient_id: str, first_name: str) -> None:
        """A live participant took a reserved place under this first name. The patient
        directory is rebuilt from the seed at every start, so the file notes the name."""
        store = self.core.store
        if store is not None:
            guests = json.loads(store.noted("guests") or "{}")
            store.note("guests", json.dumps({**guests, patient_id: first_name}))

    def day_before(self, slots: Mapping[str, str]) -> None:
        """Each appointment's slot as the run starts."""
        self.slots_before = dict(slots)
        self._note_simulation()

    def note_answering(self, conversation_id: str, persona: str) -> None:
        """A simulated patient is answering this conversation. The console labels it as
        simulated, and it must still do so after a restart: a simulated patient shown as
        a live one would be a false statement on the screen."""
        self.personas[conversation_id] = persona
        self._note_simulation()

    def _note_simulation(self) -> None:
        if self.core.store is not None:
            noted = {"personas": self.personas, "slots_before": self.slots_before}
            self.core.store.note("simulation", json.dumps(noted))

    def pick_up(self) -> None:
        """For a clinic opened from its file: take what the file notes about the app's
        own state. The run is the one that was started, and a run that was still going
        or paused when the app stopped does not go on. The live participants keep their names
        and their places, though not their links. A conversation a simulated patient
        answered is still marked as simulated."""
        store = self.core.store
        if store is None:
            return
        guests = json.loads(store.noted("guests") or "{}")
        for patient_id, first_name in guests.items():
            self.core.directory.restore_first_name(patient_id, first_name)
        self.demo_joins = len(guests)
        simulation = json.loads(store.noted("simulation") or "{}")
        self.personas.update(simulation.get("personas", {}))
        self.slots_before = dict(simulation.get("slots_before", {}))
        noted = store.noted("run")
        if noted is not None:
            run = json.loads(noted)
            self.last_run_id = run["run_id"]
            in_progress = run["state"] in ("RUNNING", "PAUSED")
            self.run_state = "INTERRUPTED" if in_progress else run["state"]
