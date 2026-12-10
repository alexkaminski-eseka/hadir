"""Raising and resolving escalations."""

from __future__ import annotations

from hadir.oversight.domain import (
    ESCALATION_BEHAVIOUR,
    Escalation,
    EscalationCategory,
    EscalationStatus,
    Urgency,
    still_with_a_person,
)
from hadir.shared.clock import Clock
from hadir.shared.errors import NotPermitted, RuleViolation
from hadir.shared.events import Actor, Ctx, EventBus, EventType
from hadir.shared.ids import new_id
from hadir.shared.repository import InMemoryRepository

SUMMARY_MAX_CHARS = 400


class EscalationService:
    def __init__(
        self, *, escalations: InMemoryRepository[Escalation], clock: Clock, bus: EventBus
    ) -> None:
        self._escalations = escalations
        self._clock = clock
        self._bus = bus

    def get(self, escalation_id: str) -> Escalation:
        return self._escalations.get(escalation_id)

    def open(self) -> list[Escalation]:
        """Open escalations, urgent ones first."""
        waiting = self._escalations.where(lambda e: e.status is EscalationStatus.OPEN)
        return sorted(waiting, key=lambda e: (e.urgency is not Urgency.URGENT, e.raised_at))

    def open_for(self, conversation_id: str) -> list[Escalation]:
        """One conversation's open escalations, urgent ones first."""
        return [e for e in self.open() if e.conversation_id == conversation_id]

    def still_with_a_person(self, conversation_id: str) -> bool:
        """Is an escalation that stopped this conversation still open?"""
        return still_with_a_person(self.open_for(conversation_id))

    def raise_(
        self,
        conversation_id: str,
        category: EscalationCategory,
        summary: str,
        suggested_action: str,
        ctx: Ctx,
    ) -> Escalation:
        behaviour = ESCALATION_BEHAVIOUR[category]
        escalation = Escalation(
            id=new_id("esc"),
            conversation_id=conversation_id,
            category=category,
            urgency=Urgency.URGENT if behaviour.urgent else Urgency.ROUTINE,
            blocking=behaviour.pauses or behaviour.closes,
            summary=summary.strip()[:SUMMARY_MAX_CHARS],
            suggested_action=suggested_action.strip()[:SUMMARY_MAX_CHARS],
            raised_at=self._clock.now(),
        )
        self._escalations.add(escalation)
        self._bus.emit(
            EventType.ESCALATION_RAISED,
            ctx,
            escalation_id=escalation.id,
            category=category.value,
            urgency=escalation.urgency.value,
            blocking=escalation.blocking,
        )
        return escalation

    def resolve(
        self,
        escalation_id: str,
        decision: EscalationStatus,
        ctx: Ctx,
        *,
        note: str = "",
        resume_conversation: bool = False,
    ) -> Escalation:
        if ctx.actor is not Actor.COORDINATOR:
            raise NotPermitted("only a coordinator can resolve an escalation")
        escalation = self.get(escalation_id)
        behaviour = ESCALATION_BEHAVIOUR[escalation.category]
        # Asked before anything changes, so a refused hand-back leaves the escalation open.
        if resume_conversation and not behaviour.back_to_the_agent:
            raise RuleViolation("a conversation stopped for distress stays with a person")
        escalation.resolve(decision, by=ctx.actor.value, note=note.strip()[:SUMMARY_MAX_CHARS])
        self._bus.emit(
            EventType.ESCALATION_RESOLVED,
            Ctx(ctx.actor, conversation_id=escalation.conversation_id, run_id=ctx.run_id),
            escalation_id=escalation.id,
            category=escalation.category.value,
            decision=decision.value,
            resume_conversation=resume_conversation,
        )
        return escalation
