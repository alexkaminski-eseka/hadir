"""Handing a conversation to a person.

One place decides what each escalation category does to the conversation.
Tools, the identity check, the guard and the turn limit all escalate through
here.

An escalation can also be raised on a conversation that is already closed or
waiting for a person: distress can arrive at any time. That one reaches a
person and changes nothing else. What was booked stands.

A third-party escalation does not stop the conversation. It holds the booking
where it is until a coordinator has resolved it.

The way back is decided here too. A conversation is still with a person while an
escalation that stopped it is open. When a coordinator resolves the last of
those, the conversation goes back to the agent or is closed, and the visit
stops saying that it is with a person.
"""

from __future__ import annotations

from hadir.engagement.domain.conversation import Conversation, ConversationStatus, Outcome
from hadir.oversight.application import EscalationService
from hadir.oversight.domain import ESCALATION_BEHAVIOUR, Escalation, EscalationCategory
from hadir.scheduling.application.service import SchedulingService
from hadir.shared.events import SYSTEM, Actor, Ctx, EventBus, EventType


class Handover:
    def __init__(
        self, *, escalations: EscalationService, scheduling: SchedulingService, bus: EventBus
    ) -> None:
        self._escalations = escalations
        self._scheduling = scheduling
        self._bus = bus

    def escalate(
        self,
        conversation: Conversation,
        category: EscalationCategory,
        summary: str,
        suggested_action: str,
        actor: Actor,
    ) -> Escalation:
        ctx = Ctx(actor, conversation.id, conversation.run_id)
        escalation = self._escalations.raise_(
            conversation.id, category, summary, suggested_action, ctx
        )
        behaviour = ESCALATION_BEHAVIOUR[category]
        if behaviour.holds_changes:
            # The booking stays where it is until a coordinator has resolved this.
            conversation.hold_changes(escalation.id)
        if conversation.status is not ConversationStatus.ACTIVE:
            # Nothing is left to pause or close, and the booking's state is not ours to change.
            return escalation
        if behaviour.closes:
            self._close_as_escalated(conversation, ctx)
        elif behaviour.pauses:
            conversation.pause()
            self._bus.emit(EventType.CONVERSATION_PAUSED, ctx, escalation_id=escalation.id)
        if escalation.blocking and conversation.appointment_id:
            self._scheduling.mark_escalated(conversation.appointment_id)
        return escalation

    def resolved(
        self, conversation: Conversation, escalation_id: str, *, hand_back: bool, actor: Actor
    ) -> None:
        """A coordinator resolved one of this conversation's escalations.

        ``hand_back`` asks for the conversation to go back to the agent. It is given
        back only when no other escalation that stopped it is still open.
        """
        escalation = self._escalations.get(escalation_id)
        # A person has looked. If this escalation held the booking, that hold ends.
        conversation.release(escalation.id)
        if self._escalations.still_with_a_person(conversation.id):
            # Another matter that stopped the conversation is open, perhaps an urgent
            # one. Nothing goes back to the agent, and nothing is closed, until then.
            return
        if escalation.blocking:
            self._back_from_a_person(conversation, escalation, hand_back, actor)
        elif escalation.category is EscalationCategory.IRREVERSIBLE_ACTION and not hand_back:
            self._keep_the_booking(conversation)
        # Any other escalation let the conversation go on. Resolving it changes nothing more.

    def _back_from_a_person(
        self, conversation: Conversation, escalation: Escalation, hand_back: bool, actor: Actor
    ) -> None:
        """The last escalation that stopped this conversation has been resolved."""
        waiting = conversation.status is ConversationStatus.PAUSED_FOR_HUMAN
        with_the_agent = hand_back if waiting else conversation.status is ConversationStatus.ACTIVE
        if conversation.appointment_id:
            self._scheduling.back_from_a_person(
                conversation.appointment_id, to_the_agent=with_the_agent
            )
        if not waiting:
            return  # closed already, as after a failed identity check: it stays closed
        if hand_back:
            conversation.resume()
            self._bus.emit(
                EventType.CONVERSATION_RESUMED,
                Ctx(actor, conversation.id, conversation.run_id),
                escalation_id=escalation.id,
            )
        else:
            # The person dealt with it, so nothing is left for the agent to do.
            self._close_as_escalated(conversation, self._by_the_system(conversation))

    def _keep_the_booking(self, conversation: Conversation) -> None:
        """A request to cancel was resolved without a cancellation, so the booking stands.

        If the conversation has reached nothing, a person has now dealt with all there
        was: the clinic's system closes it, and the visit says so. A conversation that
        has a result is left to close with that result.
        """
        if conversation.status is ConversationStatus.CLOSED or conversation.result is not None:
            return
        if conversation.appointment_id:
            self._scheduling.settled_by_a_person(conversation.appointment_id)
        self._close_as_escalated(conversation, self._by_the_system(conversation))

    def _close_as_escalated(self, conversation: Conversation, ctx: Ctx) -> None:
        conversation.close(Outcome.ESCALATED)
        self._bus.emit(
            EventType.OUTREACH_COMPLETED,
            ctx,
            outcome=Outcome.ESCALATED.value,
            purpose=conversation.purpose.value,
        )

    @staticmethod
    def _by_the_system(conversation: Conversation) -> Ctx:
        return Ctx(SYSTEM.actor, conversation.id, conversation.run_id)
