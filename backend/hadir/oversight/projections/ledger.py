"""The live ledger, computed from the event log.

Because it is a pure function of the events, a stored run can be replayed and
re-measured and will give the same numbers.

"AED protected" is not here yet. It needs the simulated patients' ground truth
and is not built yet.

A conversation counts as completed only when it was closed with a result: a
visit confirmed, moved or changed to video, or a waitlist offer accepted or
declined. Those are calls a coordinator did not have to make. A close that left
the work with a person (escalated, cancelled, no response, unresolved) is not
counted, so it adds nothing to the minutes saved.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from hadir.config import ClinicConfig
from hadir.engagement.domain.conversation import RESULTS
from hadir.shared.events import Event, EventType

_COMPLETED = frozenset(result.value for result in RESULTS)
_RESOLVING = {
    EventType.APPOINTMENT_CONFIRMED: "confirmed",
    EventType.APPOINTMENT_RESCHEDULED: "rescheduled",
    EventType.APPOINTMENT_CONVERTED_TO_VIDEO: "converted_to_video",
}


@dataclass(frozen=True)
class Ledger:
    at_risk: int
    at_risk_value_aed: int
    resolved: int
    confirmed: int
    rescheduled: int
    converted_to_video: int
    slots_freed: int
    slots_refilled: int
    refilled_value_aed: int
    conversations_completed: int  # closed with a result, not every close
    minutes_saved: int
    open_escalations: int
    urgent_open_escalations: int


def build_ledger(
    events: Iterable[Event], config: ClinicConfig, run_id: str | None = None
) -> Ledger:
    at_risk: dict[str, int] = {}
    resolved: dict[str, str] = {}
    freed = refilled = refilled_value = completed = 0
    open_escalations: dict[str, str] = {}

    for event in events:
        payload = event.payload
        # A coordinator resolves an escalation outside any run, so match it by id.
        if event.type is EventType.ESCALATION_RESOLVED:
            open_escalations.pop(payload["escalation_id"], None)
            continue
        if run_id is not None and event.run_id != run_id:
            continue

        if event.type is EventType.APPOINTMENT_FLAGGED_AT_RISK:
            at_risk[payload["appointment_id"]] = payload["value_at_risk"]
        elif event.type in _RESOLVING:
            resolved[payload["appointment_id"]] = _RESOLVING[event.type]
        elif event.type is EventType.SLOT_FREED:
            freed += 1
        elif event.type is EventType.OFFER_ACCEPTED:
            refilled += 1
            refilled_value += payload.get("value", 0)
        elif event.type is EventType.OUTREACH_COMPLETED:
            if payload.get("outcome") in _COMPLETED:
                completed += 1
        elif event.type is EventType.ESCALATION_RAISED:
            open_escalations[payload["escalation_id"]] = payload["urgency"]

    outcomes = [kind for appointment_id, kind in resolved.items() if appointment_id in at_risk]
    return Ledger(
        at_risk=len(at_risk),
        at_risk_value_aed=sum(at_risk.values()),
        resolved=len(outcomes),
        confirmed=outcomes.count("confirmed"),
        rescheduled=outcomes.count("rescheduled"),
        converted_to_video=outcomes.count("converted_to_video"),
        slots_freed=freed,
        slots_refilled=refilled,
        refilled_value_aed=refilled_value,
        conversations_completed=completed,
        minutes_saved=completed * config.minutes_per_manual_call,
        open_escalations=len(open_escalations),
        urgent_open_escalations=sum(1 for u in open_escalations.values() if u == "URGENT"),
    )
