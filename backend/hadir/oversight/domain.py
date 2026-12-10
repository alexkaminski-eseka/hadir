"""Escalations: how work is handed to a person.

The human gate is a business concept, so it is modelled here and not as a
framework feature. An escalation survives restarts and is fully audited.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from hadir.shared.errors import RuleViolation


class EscalationCategory(StrEnum):
    CLINICAL_QUESTION = "CLINICAL_QUESTION"
    DISTRESS = "DISTRESS"
    PROMPT_INJECTION = "PROMPT_INJECTION"
    IDENTITY_FAILED = "IDENTITY_FAILED"
    IRREVERSIBLE_ACTION = "IRREVERSIBLE_ACTION"
    OUT_OF_POLICY_REQUEST = "OUT_OF_POLICY_REQUEST"
    THIRD_PARTY = "THIRD_PARTY"
    AGENT_UNCERTAIN = "AGENT_UNCERTAIN"


class Urgency(StrEnum):
    ROUTINE = "ROUTINE"
    URGENT = "URGENT"


class EscalationStatus(StrEnum):
    OPEN = "OPEN"
    APPROVED = "APPROVED"
    EDITED = "EDITED"
    RESOLVED = "RESOLVED"


@dataclass(frozen=True)
class Behaviour:
    """What an escalation of this category does to the conversation."""

    agent_sees_message: bool
    pauses: bool
    closes: bool
    urgent: bool
    # The conversation goes on, and the booking is not moved or changed until a
    # coordinator has resolved the escalation.
    holds_changes: bool = False
    # A coordinator may give the stopped conversation back to the agent. Not after
    # distress: a person deals with that, and the conversation ends with them.
    back_to_the_agent: bool = True


ESCALATION_BEHAVIOUR: dict[EscalationCategory, Behaviour] = {
    EscalationCategory.CLINICAL_QUESTION: Behaviour(True, False, False, False),
    EscalationCategory.DISTRESS: Behaviour(False, True, False, True, back_to_the_agent=False),
    EscalationCategory.PROMPT_INJECTION: Behaviour(False, True, False, False),
    EscalationCategory.IDENTITY_FAILED: Behaviour(False, False, True, False),
    EscalationCategory.IRREVERSIBLE_ACTION: Behaviour(True, False, False, False),
    EscalationCategory.OUT_OF_POLICY_REQUEST: Behaviour(True, False, False, False),
    # Someone other than the patient may be writing, or the message is about someone else.
    EscalationCategory.THIRD_PARTY: Behaviour(True, False, False, False, holds_changes=True),
    EscalationCategory.AGENT_UNCERTAIN: Behaviour(True, True, False, False),
}


@dataclass
class Escalation:
    id: str
    conversation_id: str
    category: EscalationCategory
    urgency: Urgency
    blocking: bool
    summary: str
    suggested_action: str
    raised_at: datetime
    status: EscalationStatus = EscalationStatus.OPEN
    resolved_by: str | None = None
    resolution_note: str = ""

    def require_open(self) -> None:
        """Nothing is decided twice. Whoever acts on an escalation asks this first."""
        if self.status is not EscalationStatus.OPEN:
            raise RuleViolation("escalation is already resolved")

    def resolve(self, decision: EscalationStatus, by: str, note: str = "") -> None:
        self.require_open()
        if decision is EscalationStatus.OPEN:
            raise RuleViolation("a resolution must approve, edit or resolve")
        self.status = decision
        self.resolved_by = by
        self.resolution_note = note


def still_with_a_person(escalations: Iterable[Escalation]) -> bool:
    """Is the conversation these escalations belong to still waiting for a person?

    It is while one that stopped it is open. An open escalation that let the
    conversation go on, such as a clinical question, does not count.
    """
    return any(
        escalation.blocking and escalation.status is EscalationStatus.OPEN
        for escalation in escalations
    )
