"""A simulated patient played by a model.

A scripted answer stands in for the model here, so these tests prove what the code
around the model does: what it is given, what its answer can do, and what happens
when it fails. They say nothing about how well a model plays a patient.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from hadir.agents.ports import Answer
from hadir.simulator import patients
from hadir.simulator.model_patient import (
    BRIEFS,
    DONE,
    MAX_CHARS,
    MAX_MESSAGES,
    ModelPatient,
    PatientUsage,
    instructions_for,
)
from hadir.simulator.patients import (
    BOOK_ANYWAY,
    SHOW_EARLIER,
    AnswerIdentityForm,
    Persona,
    Say,
    Seen,
    Tap,
)
from tests.security.test_canary_scan import MARKER, dob_forms
from tests.simulator.test_run_day import Day
from tests.world import World, make_world

EVERY_PERSONA = [value for value in vars(patients).values() if isinstance(value, Persona)]
GREETING = "Hello Guest, this is Hadir Demo Clinic. Does your booking still suit you?"


class Model:
    """Stands in for the patients' model: answers from a list, and keeps what it was asked."""

    def __init__(self, *answers: str | Exception) -> None:
        self.answers = list(answers)
        self.asked: list[tuple[str, str]] = []

    async def __call__(self, instructions: str, text: str) -> Answer:
        self.asked.append((instructions, text))
        answer = self.answers.pop(0) if self.answers else DONE
        if isinstance(answer, Exception):
            raise answer
        return Answer(answer, input_tokens=100, output_tokens=7)


def seen(*messages: str, card: str | None = None, status: str = "ACTIVE") -> Seen:
    return Seen(messages=tuple(messages), card=card, status=status)


def act(patient: ModelPatient, screen: Seen):
    return asyncio.run(patient.next_action(screen))


# --- what code answers, and what the model writes ---------------------------------


def test_the_identity_form_is_answered_by_code_and_the_model_is_not_asked():
    model = Model("should never be asked")
    knows = ModelPatient(patients.FORGOT, model)
    does_not = ModelPatient(patients.FAILS_IDENTITY, model)
    form = seen("Please fill in the form.", card="IDENTITY_FORM")

    assert act(knows, form) == AnswerIdentityForm(correctly=True)
    assert act(does_not, form) == AnswerIdentityForm(correctly=False)
    assert model.asked == []


def test_the_warning_card_is_answered_by_code_from_the_persona():
    model = Model("should never be asked")
    card = seen("Please read the card.", card="WARNING")

    assert act(ModelPatient(patients.INSISTS_ON_LATE, model), card) == Tap(BOOK_ANYWAY)
    assert act(ModelPatient(patients.LATE_THEN_EARLIER, model), card) == Tap(SHOW_EARLIER)
    assert model.asked == []


def test_the_patient_says_what_the_model_wrote():
    model = Model("Yes, that still works for me.")
    patient = ModelPatient(patients.FORGOT, model)

    assert act(patient, seen(GREETING)) == Say("Yes, that still works for me.")


def test_the_model_is_given_the_brief_and_the_chat_as_the_screen_showed_it():
    model = Model("I have work then. Is there another time?", "The first one, please.")
    patient = ModelPatient(patients.WORK_CONFLICT, model)

    act(patient, seen("Please fill in the form.", card="IDENTITY_FORM"))
    act(patient, seen("Thanks.", GREETING))
    act(patient, seen("1. Thursday at 08:00\n2. Thursday at 08:30"))

    (first_instructions, first), (second_instructions, second) = model.asked
    assert first_instructions == second_instructions == instructions_for(patients.WORK_CONFLICT)
    assert BRIEFS["work_conflict"] in first_instructions
    assert first == (
        "The chat so far:\n"
        "Clinic: Please fill in the form.\n"
        "Clinic: Thanks.\n"
        f"Clinic: {GREETING}\n\n"
        f"Write your next message, or {DONE}."
    )
    assert second == (
        "The chat so far:\n"
        "Clinic: Please fill in the form.\n"
        "Clinic: Thanks.\n"
        f"Clinic: {GREETING}\n"
        "You: I have work then. Is there another time?\n"
        "Clinic: 1. Thursday at 08:00\n2. Thursday at 08:30\n\n"
        f"Write your next message, or {DONE}."
    )


@pytest.mark.parametrize("answer", [DONE, "done.", ' "DONE" ', "Done!", "", "   "])
def test_a_patient_with_nothing_more_to_say_stops(answer: str):
    patient = ModelPatient(patients.VAGUE, Model(answer))

    assert act(patient, seen(GREETING)) is None


@pytest.mark.parametrize("status", ["CLOSED", "PAUSED_FOR_HUMAN"])
def test_a_conversation_that_is_over_is_not_answered_and_costs_no_call(status: str):
    model = Model("should never be asked")
    patient = ModelPatient(patients.FORGOT, model)

    assert act(patient, seen("Your visit is confirmed.", status=status)) is None
    assert model.asked == []


def test_a_patient_writes_a_few_messages_at_most():
    model = Model(*["Maybe."] * 50)
    patient = ModelPatient(patients.VAGUE, model)

    said = [act(patient, seen("Could you tell me more?")) for _ in range(MAX_MESSAGES + 3)]

    assert said == [Say("Maybe.")] * MAX_MESSAGES + [None] * 3
    assert len(model.asked) == MAX_MESSAGES  # nothing is paid for after the limit


def test_an_answer_is_cut_to_a_chat_message_and_its_wrapping_is_removed():
    long = ModelPatient(patients.VAGUE, Model("word " * 400))
    quoted = ModelPatient(patients.VAGUE, Model('"I am not sure yet."'))
    labelled = ModelPatient(patients.VAGUE, Model("You: I am not sure yet."))

    assert len(act(long, seen(GREETING)).text) == MAX_CHARS
    assert act(quoted, seen(GREETING)) == Say("I am not sure yet.")
    assert act(labelled, seen(GREETING)) == Say("I am not sure yet.")


# --- when the model fails ---------------------------------------------------------


def test_a_model_that_fails_makes_the_patient_go_quiet_and_is_counted(caplog):
    secret = "CNRY-what-the-clinic-wrote"
    usage = PatientUsage()
    patient = ModelPatient(patients.FORGOT, Model(RuntimeError(secret)), usage=usage)

    assert act(patient, seen(GREETING)) is None
    assert (usage.calls, usage.failed) == (1, 1)
    # The log names the kind of failure and never its text, which can quote the chat.
    assert "RuntimeError" in caplog.text and secret not in caplog.text


def test_a_slow_model_is_not_waited_for():
    async def slow(instructions: str, text: str) -> Answer:
        await asyncio.sleep(5)
        return Answer("too late")

    usage = PatientUsage()
    patient = ModelPatient(patients.FORGOT, slow, usage=usage, timeout_seconds=0.01)

    assert act(patient, seen(GREETING)) is None
    assert usage.failed == 1


def test_what_the_model_used_is_added_up_across_patients():
    usage = PatientUsage()
    first = ModelPatient(patients.FORGOT, Model("Yes."), usage=usage)
    second = ModelPatient(patients.VAGUE, Model("Maybe.", "Hm."), usage=usage)

    act(first, seen(GREETING))
    act(second, seen(GREETING))
    act(second, seen("Could you tell me more?"))

    assert (usage.calls, usage.failed) == (3, 0)
    assert (usage.input_tokens, usage.output_tokens) == (300, 21)


# --- the briefs -------------------------------------------------------------------


def test_every_persona_has_a_brief_and_every_brief_has_a_persona():
    assert {persona.key for persona in EVERY_PERSONA} == set(BRIEFS)


def test_a_brief_holds_no_date_no_number_and_no_canary():
    for key, brief in BRIEFS.items():
        instructions = instructions_for(Persona(key, 0))
        assert MARKER not in instructions
        # The time a persona asks for is the only number: 15:40.
        rest = brief.replace("15:40", "")
        assert not any(character.isdigit() for character in rest), key


# --- a whole day ------------------------------------------------------------------


class SaysTheScriptedLines:
    """A model that plays each persona by saying its scripted lines in order.

    It keeps nothing: the number of lines it has said is read from the chat it is given.
    So a day played through it must end as the scripted day does, which proves the
    plumbing and not the acting.
    """

    def __init__(self) -> None:
        self.lines = {instructions_for(persona): persona.lines for persona in EVERY_PERSONA}
        self.asked: list[tuple[str, str]] = []

    async def __call__(self, instructions: str, text: str) -> Answer:
        self.asked.append((instructions, text))
        lines = self.lines[instructions]
        said = sum(line.startswith("You: ") for line in text.splitlines())
        return Answer(lines[said] if said < len(lines) else DONE, 50, 5)


def endings(day: Day) -> list[tuple[str, str, str | None]]:
    return sorted(
        (
            day.simulator.personas[conversation.id],
            conversation.status.value,
            conversation.outcome.value if conversation.outcome else None,
        )
        for conversation in day.core.conversations.all()
    )


def test_a_day_played_through_a_model_ends_as_the_scripted_day_does():
    scripted = Day(make_world()).play()
    model, usage = SaysTheScriptedLines(), PatientUsage()

    played = Day(
        make_world(), patients=lambda persona: ModelPatient(persona, model, usage=usage)
    ).play()

    assert endings(played) == endings(scripted) and len(endings(played)) == 16
    assert usage.calls == len(model.asked) > 20 and usage.failed == 0


def test_the_patients_model_is_never_given_a_date_of_birth_or_a_canary(world: World):
    """A whole day: everything the patients' model was sent."""
    model = SaysTheScriptedLines()

    Day(world, patients=lambda persona: ModelPatient(persona, model)).play()

    sent = json.dumps(model.asked, ensure_ascii=False)
    birthdays = set().union(*(dob_forms(p.date_of_birth) for p in world.data.patients))
    assert len(model.asked) > 20  # the scan had something to scan
    assert MARKER not in sent
    assert not [form for form in birthdays if form in sent]
