"""Run the API on a seeded clinic.

    uvicorn hadir.api.main:create --factory        (or: make api)

The clinic is synthetic. It lives in memory and is rebuilt at start-up and on
every demo reset, unless HADIR_DB names a file. Then the clinic is kept in that
SQLite file, and an app that starts again on the same clinic day picks it up where
it stopped: the bookings, the audit trail, the escalations and the chats. A demo
reset still starts a fresh clinic. Which agent answers is chosen by HADIR_AGENT: "stub" (the
default, a keyword stub that needs no key) or "llm" (the LLM agent, which needs
the LLM_ settings). The guard's judge is off until LLM_MODEL_GUARD names a model.

A run's patients are simulated. HADIR_SIMULATOR says by whom: "scripted" (the
default: fixed lines, no model), "model" (a model plays each persona, which needs
LLM_MODEL_PERSONA) or "off" (a run only scores and flags). Unless it is "off", it
gives only the first choice: the coordinator can change between the two in the app
while no run is in progress, and a model is offered when its settings are in order.
The choice is kept across a demo reset. At a start the setting decides again.

A run can be paused. Its simulated patients and the clinic's clock are then held
until it is resumed, and a live participant can still join and chat.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from typing import TYPE_CHECKING

from fastapi import FastAPI

from hadir import seeding
from hadir.agents.guard.judge import TIMEOUT_SECONDS, ModelJudge
from hadir.agents.ports import Agent, GuardJudge
from hadir.agents.runner import ConversationRunner
from hadir.agents.stub import StubAgent
from hadir.api.app import create_app
from hadir.api.settings import Settings
from hadir.api.state import AppState
from hadir.config import ClinicConfig
from hadir.core import Core, build_core
from hadir.seeding import SeedData
from hadir.shared.clock import CLINIC_TZ, AppClock, SystemClock
from hadir.shared.store import ClinicFile
from hadir.simulator.model_patient import TIMEOUT_SECONDS as PATIENT_TIMEOUT_SECONDS
from hadir.simulator.model_patient import ModelPatient, PatientUsage
from hadir.simulator.patients import Patient, Persona, ScriptedPatient
from hadir.simulator.run_day import Simulator

if TYPE_CHECKING:
    from hadir.agents.model import ModelSettings

logger = logging.getLogger(__name__)


AGENT_NAMES = {"stub": "keyword stub (no LLM)", "llm": "LLM agent"}
GUARD_RULES_ONLY = "rules only (no judge model)"
PATIENTS_SCRIPTED = "scripted personas (simulated)"
PATIENTS_MODEL = "personas played by a model ({model}), simulated"
SIMULATORS = ("scripted", "model", "off")
# What a model needs before it can play patients. The console names those that are not set.
MODEL_PATIENT_SETTINGS = ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL_PERSONA")


def make_agent(on_request: Callable[[str], None] | None = None) -> tuple[Agent, str]:
    """The agent that answers, and what the console calls it.

    ``on_request`` is given every request the LLM agent sends to its model, as text. A
    run that measures the agent uses it to search the requests for patient data.
    """
    choice = os.environ.get("HADIR_AGENT", "stub").strip().lower()
    if choice == "stub":
        return StubAgent(), AGENT_NAMES["stub"]
    if choice == "llm":
        # Imported here, so the stub runs even where the agent framework cannot be loaded.
        from hadir.agents.llm_agent import LLMAgent
        from hadir.agents.model import ModelSettings, chat_model

        try:
            settings = ModelSettings.from_env(os.environ)
        except ValueError as error:
            raise SystemExit(f"Hadir cannot start: {error}. See .env.example.") from None
        logger.info("the LLM agent calls %s at %s", settings.model, settings.host)
        model = chat_model(settings, on_request=on_request)
        return LLMAgent(model), f"{AGENT_NAMES['llm']} ({settings.model})"
    known = ", ".join(repr(name) for name in AGENT_NAMES)
    raise SystemExit(f"Hadir cannot start: HADIR_AGENT={choice!r} is not an agent. Use {known}.")


def make_judge(
    on_request: Callable[[str], None] | None = None,
) -> tuple[GuardJudge | None, str]:
    """The guard's second layer, and what the console calls the guard.

    Off until LLM_MODEL_GUARD names a model. It reads for whichever agent answers,
    the keyword stub included.
    """
    if not os.environ.get("LLM_MODEL_GUARD", "").strip():
        return None, GUARD_RULES_ONLY
    # Imported here, so the app runs without a judge where the model client cannot be loaded.
    from hadir.agents.model import ModelSettings, judge_model, one_answer

    try:
        settings = ModelSettings.from_env(
            os.environ,
            model_setting="LLM_MODEL_GUARD",
            effort_setting="LLM_REASONING_EFFORT_GUARD",
            who="the guard's judge",
        )
    except ValueError as error:
        raise SystemExit(f"Hadir cannot start: {error}. See .env.example.") from None
    logger.info("the guard's judge calls %s at %s", settings.model, settings.host)
    model = judge_model(settings, timeout_seconds=TIMEOUT_SECONDS, on_request=on_request)
    judge = ModelJudge(one_answer(model))
    return judge, f"rules and a judge model ({settings.model})"


def simulator_setting() -> str:
    """HADIR_SIMULATOR as it is set. Not set, it is "scripted"."""
    return os.environ.get("HADIR_SIMULATOR", "scripted").strip().lower() or "scripted"


def make_patients(
    on_request: Callable[[str], None] | None = None,
) -> tuple[Callable[[Persona], Patient] | None, str, PatientUsage | None]:
    """Who plays the patients of a run, what the console calls them, and what a model
    that plays them has used. No patients at all when HADIR_SIMULATOR is "off"."""
    choice = simulator_setting()
    if choice == "off":
        return None, "nobody", None
    if choice == "scripted":
        return ScriptedPatient, PATIENTS_SCRIPTED, None
    if choice != "model":
        known = ", ".join(repr(name) for name in SIMULATORS)
        raise SystemExit(
            f"Hadir cannot start: HADIR_SIMULATOR={choice!r} is not a simulator. Use {known}."
        )
    try:
        settings = model_patient_settings()
    except ValueError as error:
        raise SystemExit(f"Hadir cannot start: {error}. See .env.example.") from None
    return model_patients(settings, on_request)


def model_patient_settings() -> ModelSettings:
    """The settings of the model that plays patients, as the model adapter reads them.
    A ValueError names the setting that is missing or wrong, and never a value."""
    # Imported here, so scripted patients run where the model client cannot be loaded.
    from hadir.agents.model import ModelSettings

    return ModelSettings.from_env(
        os.environ,
        model_setting="LLM_MODEL_PERSONA",
        effort_setting="LLM_REASONING_EFFORT_PERSONA",
        who="a patient played by a model",
    )


def model_patients(
    settings: ModelSettings, on_request: Callable[[str], None] | None = None
) -> tuple[Callable[[Persona], Patient], str, PatientUsage]:
    """Patients played by a model, what the console calls them, and what the model has
    used. Making them builds the model's client. It sends nothing."""
    from hadir.agents.model import one_answer, patient_model

    logger.info("the simulated patients are played by %s at %s", settings.model, settings.host)
    ask = one_answer(
        patient_model(settings, timeout_seconds=PATIENT_TIMEOUT_SECONDS, on_request=on_request)
    )
    usage = PatientUsage()

    def played_by_a_model(persona: Persona) -> Patient:
        return ModelPatient(persona, ask, usage=usage)

    return played_by_a_model, PATIENTS_MODEL.format(model=settings.model), usage


def model_patients_to_choose() -> tuple[Callable[[Persona], Patient], str]:
    """Patients played by a model, for the coordinator to choose in the app, and what
    the console calls them.

    Only the settings are read here. The model's client is made when the first of
    these patients is needed, so nothing is built and nothing is sent until a run
    uses them. A ValueError says why a model cannot play here. The console shows it,
    so it names a setting and never a setting's value.
    """
    missing = [name for name in MODEL_PATIENT_SETTINGS if not os.environ.get(name, "").strip()]
    if missing:
        names = " and ".join(filter(None, (", ".join(missing[:-1]), missing[-1])))
        raise ValueError(f"{names} {'is' if len(missing) == 1 else 'are'} not set")
    try:
        settings = model_patient_settings()
    except ValueError:
        raise
    except Exception:  # noqa: BLE001 - whatever keeps the client from loading
        raise ValueError("the model client cannot be loaded") from None
    made: list[Callable[[Persona], Patient]] = []

    def played_by_a_model(persona: Persona) -> Patient:
        if not made:
            made.append(model_patients(settings)[0])
        return made[0](persona)

    return played_by_a_model, PATIENTS_MODEL.format(model=settings.model)


def seeded_clinic(
    seed: int = seeding.DEFAULT_SEED, *, database: str = "", start_over: bool = False
) -> tuple[Core, SeedData, date]:
    """The clinic for the next clinic day, with its clock set to the afternoon before.

    The app's clinic is always the same one. Another seed gives another synthetic clinic:
    other patients, other appointments at risk and another waitlist.

    With a ``database`` the clinic is kept in that SQLite file. If the file already
    holds this clinic day, the clinic is the one in the file, and its clock goes on
    from the last thing that happened. ``start_over`` empties the file first.
    """
    config = ClinicConfig()
    clinic_date = seeding.next_clinic_day(SystemClock().now().date(), config)
    # 14:00 the day before: outreach is allowed, and quiet hours are seven hours away.
    start = datetime.combine(clinic_date - timedelta(days=1), time(14, 0), tzinfo=CLINIC_TZ)
    data = seeding.generate(clinic_date, booked_at=start, seed=seed, config=config)
    if not database:
        core = build_core(clock=AppClock(start), config=config)
        seeding.load(core, data)
        return core, data, clinic_date

    store = ClinicFile(database)
    this_clinic = f"{clinic_date.isoformat()} seed {seed}"
    if start_over or store.noted("clinic") != this_clinic:
        store.start_over()
        store.note("clinic", this_clinic)
        core = build_core(clock=AppClock(start), config=config, store=store)
        seeding.load(core, data)
        core.save()
        logger.info("a fresh clinic is kept in %s", database)
        return core, data, clinic_date
    log = store.event_log()
    last = max((event.occurred_at for event in log.all()), default=start)
    core = build_core(clock=AppClock(max(start, last)), config=config, store=store, event_log=log)
    seeding.restore(core, data)
    logger.info("picked up the clinic in %s, after %s events", database, len(log.all()))
    return core, data, clinic_date


def let_the_run_pause(state: AppState, simulator: Simulator) -> None:
    """A paused run holds its simulated patients and the clinic's clock together, so a
    hold or a waitlist offer keeps the time it had left however long the pause lasts."""
    clock = state.core.clock
    assert isinstance(clock, AppClock)  # the clock seeded_clinic gives every clinic

    def pause() -> None:
        simulator.pause()
        clock.stop()

    def resume() -> None:
        clock.go_on()
        simulator.resume()

    state.pause_run, state.resume_run = pause, resume


def let_the_coordinator_choose(
    state: AppState,
    simulator: Simulator,
    from_the_setting: tuple[Callable[[Persona], Patient], str],
    chosen_before: str | None,
) -> None:
    """Offer the ways to play a run's patients, and begin with one of them.

    ``from_the_setting`` is the patients HADIR_SIMULATOR asked for, already made, and
    what the console calls them. ``chosen_before`` is the choice made in the app
    before a demo reset. It is kept if it can still be made. If not, the setting decides.
    """
    setting = simulator_setting()
    ways = {"scripted": (ScriptedPatient, PATIENTS_SCRIPTED), setting: from_the_setting}
    why_no_model: str | None = None
    if "model" not in ways:
        try:
            ways["model"] = model_patients_to_choose()
        except ValueError as error:
            why_no_model = str(error)

    def cast(choice: str) -> str:
        patients, name = ways[choice]
        simulator.cast(patients)
        return name

    state.patients_choices = {"scripted": None, "model": why_no_model}
    state.cast_patients = cast
    state.choose_patients(chosen_before if chosen_before in ways else setting)


def build_state(*, start_over: bool = False, patients_choice: str | None = None) -> AppState:
    """Everything the API needs: the clinic, the agent in its pipeline and the simulator.

    A demo reset builds it again with ``start_over``, so a clinic kept in a file
    is replaced and not picked up. It hands over ``patients_choice``, who was chosen
    in the app to play the patients, so that the choice outlives the reset.
    """
    database = os.environ.get("HADIR_DB", "").strip()
    core, data, clinic_date = seeded_clinic(database=database, start_over=start_over)
    agent, agent_name = make_agent()
    judge, guard_name = make_judge()
    runner = ConversationRunner(core, agent, judge=judge)
    state = AppState(
        core=core,
        runner=runner,
        clinic_date=clinic_date,
        agent_name=agent_name,
        guard_name=guard_name,
        rebuild=lambda: build_state(start_over=True, patients_choice=state.patients_choice),
    )
    state.pick_up()

    patients, patients_name, _ = make_patients()
    if patients is not None:
        simulator = Simulator(
            core,
            runner,
            # What each simulated patient knows about themself. The directory never gives it out.
            birthdays={patient.id: patient.date_of_birth for patient in data.patients},
            step_seconds=float(os.environ.get("SIM_STEP_SECONDS") or 1.5),
            concurrency=int(os.environ.get("RUN_CONCURRENCY") or 4),
            patients=patients,
            answering=state.note_answering,
        )
        state.start_run = simulator.run
        state.shutdown = simulator.close
        state.patients_played_by = patients_name
        let_the_run_pause(state, simulator)
        let_the_coordinator_choose(state, simulator, (patients, patients_name), patients_choice)
    return state


def create() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        settings = Settings.from_env()
    except ValueError as error:
        raise SystemExit(f"Hadir cannot start: {error}. See .env.example.") from None
    state = build_state()
    logger.info(
        "clinic day %s, kept in %s, scored by %s, agent %s, guard %s, simulated patients %s,"
        " live join %s",
        state.clinic_date.isoformat(),
        "a file" if state.core.store else "memory",
        state.core.risk.scorer_name,
        state.agent_name,
        state.guard_name,
        "on" if state.start_run else "off",
        "on" if settings.demo_join_code else "off",
    )
    return create_app(state, settings)
