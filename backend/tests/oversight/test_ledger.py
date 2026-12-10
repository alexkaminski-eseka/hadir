"""What the ledger counts as a conversation the agent completed.

"Minutes saved" is the number of completed conversations times the minutes of a
manual call. A conversation counts only when the agent closed it with a result.
A close that left the work with a person saved nobody a call.
"""

from __future__ import annotations

import pytest

from hadir.config import ClinicConfig
from hadir.engagement.domain.conversation import RESULTS, Outcome
from hadir.oversight.projections.ledger import build_ledger
from hadir.scheduling.domain.slot_types import SlotType
from hadir.shared.events import Actor, Event, EventType, events_of
from tests.builders import NOW
from tests.world import WRONG_DOB, World


def close(outcome: str | None, run_id: str = "run-1") -> Event:
    payload = {"purpose": "OUTREACH"} if outcome is None else {"outcome": outcome}
    return Event(EventType.OUTREACH_COMPLETED, Actor.AGENT, NOW, payload, run_id=run_id)


@pytest.mark.parametrize("outcome", sorted(Outcome))
def test_a_close_counts_only_when_it_has_a_result(outcome: Outcome):
    ledger = build_ledger([close(outcome.value)], ClinicConfig())

    counted = 1 if outcome in RESULTS else 0
    assert ledger.conversations_completed == counted
    assert ledger.minutes_saved == counted * ClinicConfig().minutes_per_manual_call


def test_the_outcomes_that_do_not_count_are_the_ones_that_leave_work_for_a_person():
    not_counted = {outcome.value for outcome in Outcome if outcome not in RESULTS}

    assert not_counted == {"ESCALATED", "CANCELLED", "NO_RESPONSE", "UNRESOLVED"}


def test_a_close_with_no_outcome_is_not_counted():
    assert build_ledger([close(None)], ClinicConfig()).conversations_completed == 0


def test_completed_conversations_are_counted_for_one_run():
    events = [
        close("CONFIRMED", "run-1"),
        close("RESCHEDULED", "run-1"),
        close("CONFIRMED", "run-2"),
    ]

    assert build_ledger(events, ClinicConfig(), "run-1").conversations_completed == 2
    assert build_ledger(events, ClinicConfig()).conversations_completed == 3


def test_three_closes_of_which_one_saved_a_call(world: World):
    core, tools = world.core, world.core.outreach_tools

    # The agent confirms a visit and closes the conversation.
    confirmed = world.start_verified(world.demo_appointment(SlotType.SPIROMETRY))
    assert tools.confirm_appointment(confirmed.id)["ok"]
    assert tools.end_conversation(confirmed.id, "CONFIRMED")["ok"]
    # The agent closes a conversation in which nothing was resolved.
    undecided = world.start_verified(world.demo_appointment(SlotType.FOLLOW_UP))
    assert tools.end_conversation(undecided.id, "UNRESOLVED")["ok"]
    # The system closes a conversation after two failed identity checks. A person takes over.
    stranger = world.start(world.demo_appointment(SlotType.NEW_CONSULT))
    assert tools.request_identity_check(stranger.id)["ok"]
    core.patient.submit_identity(stranger.id, WRONG_DOB)
    core.patient.submit_identity(stranger.id, WRONG_DOB)

    closes = sorted(e.payload["outcome"] for e in events_of(core.log, EventType.OUTREACH_COMPLETED))
    ledger = core.ledger("run-test")

    assert closes == ["CONFIRMED", "ESCALATED", "UNRESOLVED"]
    assert ledger.conversations_completed == 1
    assert ledger.minutes_saved == core.config.minutes_per_manual_call
