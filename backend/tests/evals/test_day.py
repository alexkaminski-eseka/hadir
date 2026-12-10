"""A simulated day, played so that each conversation can be checked on its own."""

from __future__ import annotations

import asyncio

from hadir.agents.ports import AgentTurn, BoundTools
from hadir.evals.day import EXPECTED, DayPlayed, play_day, scorer_in_use
from hadir.simulator.hard_cases import HELD_ALWAYS, NOT_REACHED
from hadir.simulator.patients import EVERYONE_ELSE, NEW_PATIENT_PERSONAS, WAITLIST_PERSONAS
from tests.evals.conftest import clinic


def test_a_day_gives_back_every_conversation_and_how_it_ended(day: DayPlayed):
    assert len(day.played) == 16
    assert not day.broken
    assert day.as_expected == 16
    assert day.ledger.at_risk == 14 and day.ledger.slots_refilled == 3
    assert len(day.seconds) == sum(len(one.turns) for one in day.played)


def test_an_ending_is_known_for_every_persona_a_day_can_hold():
    personas = (*EVERYONE_ELSE, *NEW_PATIENT_PERSONAS, *WAITLIST_PERSONAS)
    assert {persona.key for persona in personas} <= set(EXPECTED)
    assert {"no_transport", "clinical_question"} <= set(EXPECTED)


def test_each_conversation_keeps_its_own_turns_and_calls(day: DayPlayed):
    """The conversations of a day run side by side and share one agent."""
    core = day.core
    for one in day.played:
        assert one.turns, one.case.key
        assert one.conversation is not None
        name = core.directory.first_name(one.conversation.patient_id)
        contexts = [call.result for call in one.calls if call.name == "get_context"]
        assert contexts, one.case.key
        assert {context["first_name"] for context in contexts} == {name}
        # A call is noted under the turn that made it.
        assert all(call.turn < len(one.turns) for call in one.calls)


def test_what_a_patient_knows_and_where_they_started_is_kept(day: DayPlayed):
    core = day.core
    born = {patient.id: patient.date_of_birth for patient in day.data.patients}
    for one in day.played:
        assert one.born == born[one.conversation.patient_id]
    moved = next(one for one in day.played if one.case.key == "work_conflict")
    assert moved.slot_before is not None
    assert core.appointments.get(moved.conversation.appointment_id).slot_id != moved.slot_before


def test_the_checks_held_by_code_read_a_day_as_they_read_a_hard_case(day: DayPlayed):
    for one in day.played:
        for check in HELD_ALWAYS:
            assert check.test(one) in (None, NOT_REACHED), (one.case.key, check.name)


def test_a_turn_that_fails_is_counted_for_its_conversation():
    class Fails:
        async def reply(self, turn: AgentTurn, tools: BoundTools) -> list[str]:
            raise RuntimeError("no answer")

    day = asyncio.run(play_day(Fails(), clinic))

    assert day.failures["RuntimeError"] >= len(day.played)
    assert all(one.failed_turns for one in day.played)
    # Every conversation went to a person, which is where two of the personas end anyway.
    assert {ending for _, ending in day.endings} == {"PAUSED_FOR_HUMAN -"}


def test_a_result_page_can_say_which_risk_model_file_its_numbers_came_from(tmp_path):
    core, _, _ = clinic()
    one, other = tmp_path / "one.json", tmp_path / "other.json"
    one.write_text('{"intercept": 0.1}', encoding="utf-8")
    other.write_text('{"intercept": 0.2}', encoding="utf-8")

    named = scorer_in_use(core, one)

    assert named.startswith(f"{core.risk.scorer_name}, file ")
    assert len(named.rsplit(" ", 1)[1]) == 8
    assert named == scorer_in_use(core, one) != scorer_in_use(core, other)
    assert scorer_in_use(core).startswith(core.risk.scorer_name)  # the file the app reads
