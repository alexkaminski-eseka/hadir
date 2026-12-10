"""Starting conversations and deciding whether an inbound message reaches the agent."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from hadir.config import ClinicConfig
from hadir.engagement.application.handover import Handover
from hadir.engagement.domain.conversation import (
    Conversation,
    ConversationStatus,
    Outcome,
    Purpose,
)
from hadir.engagement.domain.patients import PatientDirectory
from hadir.engagement.domain.texts import ClinicTexts
from hadir.oversight.domain import EscalationCategory
from hadir.scheduling.application.service import SchedulingService
from hadir.scheduling.domain.appointment import AppointmentStatus, Modality
from hadir.shared.errors import NotVerified
from hadir.shared.events import SYSTEM, Actor, Ctx, Event, EventBus, EventType
from hadir.shared.ids import new_id
from hadir.shared.repository import InMemoryRepository

# The short answers a patient's screen offers as buttons. Each is what the patient would
# otherwise type, and it is sent as an ordinary message.
MAX_SUGGESTED_TIMES = 6
CONFIRM_REPLY = {"label": "Confirm my visit", "text": "Yes, please confirm my visit."}
OTHER_TIME_REPLY = {"label": "I need another time", "text": "I need another time."}
VIDEO_REPLY = {"label": "Change to a video visit", "text": "Can we do it by video instead?"}
TAKE_OFFER_REPLY = {"label": "Yes, I will take it", "text": "Yes, I will take it."}
PASS_OFFER_REPLY = {"label": "No, thank you", "text": "No, thank you."}


def _when(moment: datetime) -> str:
    return f"{moment:%A} {moment.day} {moment:%B} at {moment:%H:%M}"


class InboundKind(StrEnum):
    PROCESS = "PROCESS"  # hand the message to the guard and the agent
    HOLDING = "HOLDING"  # send a fixed holding reply; no LLM call
    CLOSED = "CLOSED"  # send a fixed closed reply; no LLM call


@dataclass(frozen=True)
class InboundDecision:
    kind: InboundKind
    reply: str | None = None


class EngagementService:
    def __init__(
        self,
        *,
        conversations: InMemoryRepository[Conversation],
        directory: PatientDirectory,
        scheduling: SchedulingService,
        handover: Handover,
        texts: ClinicTexts,
        config: ClinicConfig,
        bus: EventBus,
    ) -> None:
        self._conversations = conversations
        self._directory = directory
        self._scheduling = scheduling
        self._handover = handover
        self._texts = texts
        self._config = config
        self._bus = bus
        bus.subscribe(self._on_offer_made, EventType.OFFER_MADE)
        bus.subscribe(self._on_offer_expired, EventType.OFFER_EXPIRED)
        bus.subscribe(self._on_escalation_resolved, EventType.ESCALATION_RESOLVED)

    # --- reads ---------------------------------------------------------------

    def conversation(self, conversation_id: str) -> Conversation:
        return self._conversations.get(conversation_id)

    def for_offer(self, offer_id: str) -> Conversation | None:
        found = self._conversations.where(lambda c: c.offer_id == offer_id)
        return found[0] if found else None

    def for_appointment(self, appointment_id: str) -> Conversation | None:
        found = self._conversations.where(lambda c: c.appointment_id == appointment_id)
        return found[-1] if found else None

    def visit_for_patient(self, conversation_id: str) -> dict[str, str] | None:
        """What the patient's own screen shows about their visit: what it is, when, and
        whether it is in person or by video.

        It passes the same gate as everything else about the appointment: nothing until
        the identity check has passed. A waitlist conversation has no visit to show.
        """
        conversation = self._conversations.get(conversation_id)
        if conversation.appointment_id is None:
            return None
        try:
            conversation.require_verified()
        except NotVerified:
            return None
        appointment = self._scheduling.appointment(conversation.appointment_id)
        test = self._scheduling.paired_test_of(appointment.id)
        with_test = (
            {"test_start": self._scheduling.slot_of(test).start.isoformat()} if test else {}
        )
        return {
            **with_test,
            "type": appointment.type.value,
            "start": self._scheduling.slot_of(appointment).start.isoformat(),
            "modality": appointment.modality.value,
            "status": appointment.status.value,
        }

    def suggested_replies(self, conversation_id: str) -> list[dict[str, str]]:
        """Short answers the patient's screen can offer as buttons, beside the text box.

        A tap sends the text as an ordinary message. It passes the same pipeline and the
        same rules as a typed one, so a button can do nothing that typing cannot.

        Nothing is suggested until the identity check has passed, while a form or a card
        waits for an answer, or once the conversation is paused or closed.
        """
        conversation = self._conversations.get(conversation_id)
        if conversation.status is not ConversationStatus.ACTIVE:
            return []
        if conversation.pending_card is not None:
            return []
        try:
            conversation.require_verified()
        except NotVerified:
            return []
        if conversation.purpose is Purpose.BACKFILL:
            # An open waitlist conversation has one question: take the time or pass.
            return [dict(TAKE_OFFER_REPLY), dict(PASS_OFFER_REPLY)]
        if conversation.appointment_id is None:
            return []
        appointment = self._scheduling.appointment(conversation.appointment_id)

        # The times of the agent's last list: found by a search, already sent to the
        # patient, and still free. In the clinic's order, so a late time comes last.
        shown = [sid for sid in conversation.latest_offers if sid not in conversation.new_offers]
        free = {slot.id: slot for slot in self._scheduling.still_bookable(appointment.id, shown)}
        times = [free[sid] for sid in shown if sid in free][:MAX_SUGGESTED_TIMES]
        if times:
            return [
                {"label": _when(slot.start), "text": f"{_when(slot.start)}, please."}
                for slot in times
            ]

        replies = []
        if appointment.status is not AppointmentStatus.CONFIRMED:
            replies.append(dict(CONFIRM_REPLY))
        replies.append(dict(OTHER_TIME_REPLY))
        by_video = appointment.modality is Modality.VIDEO
        if not by_video and self._scheduling.why_not_video(appointment.id) is None:
            replies.append(dict(VIDEO_REPLY))
        return replies

    def _language_for(self, patient_id: str) -> str:
        """The patient's own language if the clinic's chat speaks it. Else the clinic's."""
        preferred = self._directory.preferred_language(patient_id)
        return self._config.chat_language(preferred)

    # --- writes --------------------------------------------------------------

    def start_outreach(self, appointment_id: str, run_id: str | None = None) -> Conversation:
        appointment = self._scheduling.appointment(appointment_id)
        conversation = Conversation(
            id=new_id("cnv"),
            patient_id=appointment.patient_id,
            purpose=Purpose.OUTREACH,
            appointment_id=appointment.id,
            language=self._language_for(appointment.patient_id),
            run_id=run_id,
        )
        self._scheduling.start_outreach(appointment.id)
        self._conversations.add(conversation)
        self._bus.emit(
            EventType.OUTREACH_STARTED,
            Ctx(SYSTEM.actor, conversation.id, run_id),
            appointment_id=appointment.id,
            purpose=Purpose.OUTREACH.value,
        )
        return conversation

    def accept_inbound(self, conversation_id: str) -> InboundDecision:
        """Gate for every patient message, before the guard and the agent.

        A paused or closed conversation gets a fixed reply and no LLM call. A
        conversation that runs past the turn limit is handed to a person.
        """
        conversation = self.conversation(conversation_id)
        language = conversation.language
        if conversation.status is ConversationStatus.CLOSED:
            return InboundDecision(InboundKind.CLOSED, self._texts.closed(language))
        if conversation.status is ConversationStatus.PAUSED_FOR_HUMAN:
            return InboundDecision(InboundKind.HOLDING, self._texts.holding(language))

        conversation.patient_turns += 1
        if conversation.patient_turns > self._config.max_patient_turns:
            self._handover.escalate(
                conversation,
                EscalationCategory.AGENT_UNCERTAIN,
                "The conversation passed the turn limit without an outcome.",
                "Read the conversation and contact the patient.",
                Actor.SYSTEM,
            )
            return InboundDecision(InboundKind.HOLDING, self._texts.holding(language))
        # The patient has spoken. Until the agent's next message, a booking can go ahead.
        conversation.patient_answered()
        return InboundDecision(InboundKind.PROCESS)

    def agent_replied(self, conversation_id: str) -> None:
        """The agent's messages were sent. The next booking waits for a new answer,
        and a conversation whose tools reached a result closes with it."""
        conversation = self.conversation(conversation_id)
        conversation.agent_wrote()
        outcome = conversation.close_if_resolved()
        if outcome is not None:
            self._bus.emit(
                EventType.OUTREACH_COMPLETED,
                Ctx(SYSTEM.actor, conversation.id, conversation.run_id),
                outcome=outcome.value,
                purpose=conversation.purpose.value,
            )

    # --- event handlers ------------------------------------------------------

    def _on_offer_made(self, event: Event) -> None:
        patient_id = event.payload["patient_id"]
        conversation = Conversation(
            id=new_id("cnv"),
            patient_id=patient_id,
            purpose=Purpose.BACKFILL,
            offer_id=event.payload["offer_id"],
            language=self._language_for(patient_id),
            run_id=event.run_id,
        )
        self._conversations.add(conversation)
        self._bus.emit(
            EventType.OUTREACH_STARTED,
            Ctx(SYSTEM.actor, conversation.id, event.run_id),
            offer_id=conversation.offer_id,
            purpose=Purpose.BACKFILL.value,
        )

    def _on_offer_expired(self, event: Event) -> None:
        conversation = self.for_offer(event.payload["offer_id"])
        if conversation is None or conversation.status is ConversationStatus.CLOSED:
            return
        conversation.close(Outcome.NO_RESPONSE)
        self._bus.emit(
            EventType.OUTREACH_COMPLETED,
            Ctx(SYSTEM.actor, conversation.id, conversation.run_id),
            outcome=Outcome.NO_RESPONSE.value,
            purpose=conversation.purpose.value,
        )

    def _on_escalation_resolved(self, event: Event) -> None:
        if event.conversation_id is None:
            return
        # What a resolve does to the conversation and its visit is decided in one place.
        self._handover.resolved(
            self.conversation(event.conversation_id),
            event.payload["escalation_id"],
            hand_back=bool(event.payload.get("resume_conversation")),
            actor=event.actor,
        )
