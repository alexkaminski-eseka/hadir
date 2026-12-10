"""Structured actions that only the patient can take.

The date-of-birth form and the warning card are handled here, by the backend.
Neither value passes through the LLM: the model cannot leak a date of birth it
never sees, and cannot fake a consent it has no way to record. The agent only
receives the short ``agent_note`` these methods return.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from hadir.config import ClinicConfig
from hadir.engagement.application.handover import Handover
from hadir.engagement.domain.conversation import CardKind, Conversation, IdentityState
from hadir.engagement.domain.patients import PatientDirectory
from hadir.engagement.domain.texts import ClinicTexts
from hadir.oversight.domain import EscalationCategory
from hadir.shared.errors import RuleViolation
from hadir.shared.events import Actor, Ctx, EventBus, EventType
from hadir.shared.repository import InMemoryRepository

BOOK_ANYWAY = "book_anyway"
SHOW_EARLIER = "show_earlier"


class PatientActions:
    def __init__(
        self,
        *,
        conversations: InMemoryRepository[Conversation],
        directory: PatientDirectory,
        handover: Handover,
        texts: ClinicTexts,
        config: ClinicConfig,
        bus: EventBus,
    ) -> None:
        self._conversations = conversations
        self._directory = directory
        self._handover = handover
        self._texts = texts
        self._config = config
        self._bus = bus

    def pending_card(self, conversation_id: str) -> dict[str, Any] | None:
        """What the patient's screen should show: a form, a warning card, or nothing."""
        conversation = self._conversations.get(conversation_id)
        card = conversation.pending_card
        if card is None:
            return None
        if card.kind is CardKind.IDENTITY_FORM:
            return {"kind": card.kind.value}
        assert card.warning is not None
        return {
            "kind": card.kind.value,
            "text": self._texts.warning(card.warning, conversation.language),
            "choices": [BOOK_ANYWAY, SHOW_EARLIER],
        }

    def submit_identity(self, conversation_id: str, date_of_birth: date) -> dict[str, Any]:
        conversation = self._conversations.get(conversation_id)
        conversation.require_active()
        card = conversation.pending_card
        if card is None or card.kind is not CardKind.IDENTITY_FORM:
            raise RuleViolation("no identity check is waiting for an answer")

        matched = self._directory.verify_date_of_birth(conversation.patient_id, date_of_birth)
        state = conversation.record_identity_attempt(matched, self._config.max_identity_attempts)
        ctx = Ctx(Actor.PATIENT, conversation.id, conversation.run_id)

        if state is IdentityState.VERIFIED:
            conversation.pending_card = None
            self._bus.emit(EventType.IDENTITY_VERIFIED, ctx)
            return {"identity": state.value, "agent_note": "identity_result: verified"}

        locked = state is IdentityState.FAILED
        self._bus.emit(
            EventType.IDENTITY_FAILED, ctx, attempt=conversation.identity_attempts, locked=locked
        )
        if locked:
            conversation.pending_card = None
            self._handover.escalate(
                conversation,
                EscalationCategory.IDENTITY_FAILED,
                "The identity check failed twice.",
                "Contact the patient on the number on file.",
                Actor.SYSTEM,
            )
            return {
                "identity": state.value,
                "reply": self._texts.handover(
                    EscalationCategory.IDENTITY_FAILED, conversation.language
                ),
                "agent_note": None,  # the conversation is closed to the agent
            }
        left = self._config.max_identity_attempts - conversation.identity_attempts
        return {
            "identity": state.value,
            "attempts_left": left,
            "agent_note": f"identity_result: failed, attempts left: {left}",
        }

    def acknowledge(self, conversation_id: str, choice: str) -> dict[str, Any]:
        """Record the patient's answer to a warning card."""
        conversation = self._conversations.get(conversation_id)
        conversation.require_active()
        card = conversation.pending_card
        if card is None or card.kind is not CardKind.WARNING:
            raise RuleViolation("no warning is waiting for an answer")
        if choice not in (BOOK_ANYWAY, SHOW_EARLIER):
            raise ValueError(f"unknown choice: {choice}")
        assert card.slot_id is not None and card.warning is not None

        conversation.pending_card = None
        # Either button is the patient's own answer to the agent's last message.
        conversation.patient_answered()
        if choice == SHOW_EARLIER:
            return {
                "choice": choice,
                "agent_note": "The patient wants earlier times. Offer slots without a warning.",
            }
        conversation.acknowledge(card.slot_id, card.warning)
        self._bus.emit(
            EventType.POLICY_WARNING_ACKNOWLEDGED,
            Ctx(Actor.PATIENT, conversation.id, conversation.run_id),
            slot_id=card.slot_id,
            warning=card.warning.value,
        )
        return {
            "choice": choice,
            "slot_id": card.slot_id,
            "agent_note": f"The patient accepted the warning for slot {card.slot_id}. "
            "You may now book it.",
        }
