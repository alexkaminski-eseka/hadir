"""What the coordinator can do.

These actions run with the coordinator as the actor. They are the only path to
anything irreversible, such as cancelling an appointment without rebooking it.
"""

from __future__ import annotations

from typing import Any

from hadir.engagement.domain.conversation import Conversation, Outcome
from hadir.engagement.domain.patients import PatientDirectory
from hadir.oversight.application import EscalationService
from hadir.oversight.domain import Escalation, EscalationCategory, EscalationStatus
from hadir.scheduling.application.service import SchedulingService
from hadir.shared.errors import RuleViolation
from hadir.shared.events import Actor, Ctx, EventBus, EventType
from hadir.shared.repository import InMemoryRepository


class CoordinatorActions:
    def __init__(
        self,
        *,
        escalations: EscalationService,
        conversations: InMemoryRepository[Conversation],
        scheduling: SchedulingService,
        directory: PatientDirectory,
        bus: EventBus,
    ) -> None:
        self._escalations = escalations
        self._conversations = conversations
        self._scheduling = scheduling
        self._directory = directory
        self._bus = bus

    def escalation_card(self, escalation_id: str) -> dict[str, Any]:
        """Everything the coordinator needs to act. The only place a phone number appears."""
        escalation = self._escalations.get(escalation_id)
        conversation = self._conversations.get(escalation.conversation_id)
        return {
            "escalation_id": escalation.id,
            "conversation_id": conversation.id,
            "category": escalation.category.value,
            "urgency": escalation.urgency.value,
            # True if it stopped the conversation. While one of those is open, the
            # conversation stays with a person, whatever else is resolved.
            "blocking": escalation.blocking,
            "status": escalation.status.value,
            "summary": escalation.summary,
            "suggested_action": escalation.suggested_action,
            "patient_name": self._directory.display_name(conversation.patient_id),
            "patient_phone": self._directory.phone_for_escalation(conversation.patient_id),
            "raised_at": escalation.raised_at.isoformat(),
        }

    def resolve(
        self,
        escalation_id: str,
        decision: str,
        *,
        note: str = "",
        resume_conversation: bool = False,
    ) -> Escalation:
        return self._escalations.resolve(
            escalation_id,
            EscalationStatus(decision),
            Ctx(Actor.COORDINATOR),
            note=note,
            resume_conversation=resume_conversation,
        )

    def release_test(self, slot_id: str, *, run_id: str | None = None) -> dict[str, str]:
        """The doctor says that the visit in this slot needs no breathing test.

        The slot may be the visit's or the test's. The test's slot is freed, and the
        waitlist is offered it.
        """
        freed = self._scheduling.release_paired_test(
            slot_id, Ctx(Actor.COORDINATOR, run_id=run_id)
        )
        return {"slot_id": freed.id, "status": "RELEASED"}

    def approve_cancellation(self, escalation_id: str, *, note: str = "") -> None:
        """Approve a patient's request to cancel without rebooking.

        Every refusal comes before the first change, so a refused approval changes
        nothing. A request that was already resolved cannot be approved afterwards.
        """
        escalation = self._escalations.get(escalation_id)
        if escalation.category is not EscalationCategory.IRREVERSIBLE_ACTION:
            raise RuleViolation("this escalation is not a cancellation request")
        escalation.require_open()
        conversation = self._conversations.get(escalation.conversation_id)
        if conversation.appointment_id is None:
            raise RuleViolation("this conversation has no appointment")

        ctx = Ctx(Actor.COORDINATOR, conversation.id, conversation.run_id)
        # The last refusal: a visit that is already cancelled is not cancelled again.
        self._scheduling.cancel(conversation.appointment_id, ctx)
        conversation.close(Outcome.CANCELLED)
        self._bus.emit(
            EventType.OUTREACH_COMPLETED,
            ctx,
            outcome=Outcome.CANCELLED.value,
            purpose=conversation.purpose.value,
        )
        # Resolving comes last. By now the conversation is closed and the visit is
        # cancelled, so the resolve finds nothing left to close or to change.
        self._escalations.resolve(escalation_id, EscalationStatus.APPROVED, ctx, note=note)
