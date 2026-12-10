"""The agent's tools.

Rules every tool follows:

* The only handle is a ``conversation_id``. No tool takes a patient, an
  appointment or an arbitrary slot, so a hijacked agent has no way to name
  someone else's data.
* Appointment details need a verified identity. That is checked here, in code.
* A slot can only be held or booked if this conversation was offered it.
* A slot with a clinic warning needs the patient's own acknowledgement, which
  no tool can record.
* An action that books, moves, changes or declines waits for the patient's answer
  to the agent's last message, and a slot can be held only once the patient has
  been shown it. No tool can record that answer either.
* Once a third party has been flagged, nothing is moved, changed to video, taken
  from the waitlist or declined until a coordinator has resolved it. No tool can.
  The visit can still be confirmed as it stands.
* There is no tool for cancelling, for listing the day, or for reading another
  patient.

Tools return plain dictionaries. A refusal comes back as
``{"ok": False, "code": ...}`` so the model can react to it.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from datetime import date, datetime, timedelta
from typing import Any

from hadir.config import ClinicConfig
from hadir.engagement.application.handover import Handover
from hadir.engagement.domain.conversation import (
    CardKind,
    Conversation,
    IdentityState,
    Outcome,
    PendingCard,
    Purpose,
    ReasonCode,
)
from hadir.engagement.domain.patients import PatientDirectory
from hadir.engagement.domain.texts import ClinicTexts
from hadir.oversight.domain import EscalationCategory
from hadir.risk.application import RiskService
from hadir.scheduling.application.backfill import BackfillService
from hadir.scheduling.application.service import SchedulingService, TimeOfDay
from hadir.scheduling.domain.appointment import Appointment, Modality
from hadir.scheduling.domain.policy import PolicyWarning, RankedSlot, Why
from hadir.scheduling.domain.slot_types import SlotType
from hadir.shared.clock import CLINIC_TZ, Clock
from hadir.shared.errors import DomainError, IdentityLocked, NotPermitted, RuleViolation
from hadir.shared.events import Actor, Ctx, EventBus, EventType
from hadir.shared.repository import InMemoryRepository

logger = logging.getLogger(__name__)

TYPE_LABELS = {
    SlotType.NEW_CONSULT: "new patient consultation",
    SlotType.FOLLOW_UP: "follow-up visit",
    SlotType.SPIROMETRY: "breathing test (spirometry)",
    SlotType.SCREENING_CONSULT: "lung screening consultation",
}

WHY_TEXT = {
    Why.SAME_DAY_TEST: "leaves time for a same-day breathing test",
    Why.EARLIEST: "earliest available",
    Why.REQUESTED: "the time the patient asked for",
    Why.LATE_SLOT: "late in the clinic day: a same-day breathing test may not fit",
}

# What a move says when it takes a video visit past the clinic's days for video. It
# states the fact and nothing else, so it reads well if the agent passes it on as it is.
BACK_IN_PERSON_NOTE = (
    "This was a video visit. On the new day it is an in-person visit again, because the "
    "clinic allows a video visit only for a follow-up within {days} days of the visit it "
    "follows."
)

LOCKED_NOTE = (
    "Appointment details are locked until the identity check passes. Do not mention the "
    "specialty, the appointment type or the time."
)


def when_label(moment: datetime) -> str:
    return f"{moment:%A} {moment.day} {moment:%B} at {moment:%H:%M}"


def tool(method: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Mark a method as an agent tool and turn refusals into error results."""

    @functools.wraps(method)
    def wrapper(self: Any, conversation_id: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            result = method(self, conversation_id, *args, **kwargs)
        except DomainError as error:
            code, message = error.code, str(error)
        except (ValueError, TypeError) as error:
            code, message = "INVALID_ARGUMENT", str(error)
        else:
            return {"ok": True, **result}
        # Log the refusal by name and code only: never arguments or message content.
        logger.info("tool %s refused in %s: %s", method.__name__, conversation_id, code)
        return {"ok": False, "code": code, "message": message}

    wrapper.is_tool = True  # type: ignore[attr-defined]
    return wrapper


def tool_names(tools: object) -> list[str]:
    return sorted(
        name
        for name in dir(tools)
        if not name.startswith("_") and getattr(getattr(tools, name), "is_tool", False)
    )


class ConversationTools:
    """Tools shared by outreach and backfill conversations."""

    purpose: Purpose

    def __init__(
        self,
        *,
        conversations: InMemoryRepository[Conversation],
        directory: PatientDirectory,
        scheduling: SchedulingService,
        backfill: BackfillService,
        handover: Handover,
        risk: RiskService,
        texts: ClinicTexts,
        config: ClinicConfig,
        clock: Clock,
        bus: EventBus,
    ) -> None:
        self._conversations = conversations
        self._directory = directory
        self._scheduling = scheduling
        self._backfill = backfill
        self._handover = handover
        self._risk = risk
        self._texts = texts
        self._config = config
        self._clock = clock
        self._bus = bus

    # --- shared tools --------------------------------------------------------

    @tool
    def get_context(self, conversation_id: str) -> dict[str, Any]:
        conversation = self._load(conversation_id)
        context: dict[str, Any] = {
            "first_name": self._directory.first_name(conversation.patient_id),
            "clinic_name": self._config.clinic_name,
            "language": conversation.language,
            "identity": conversation.identity.value,
            "purpose": conversation.purpose.value,
        }
        if conversation.identity is not IdentityState.VERIFIED:
            context["summary"] = (
                "an upcoming appointment"
                if conversation.purpose is Purpose.OUTREACH
                else "a waitlist request"
            )
            context["note"] = LOCKED_NOTE
            return context
        # Today at the clinic, so "tomorrow" and "how far away" are not guesses.
        today = self._clock.now().date()
        context["today"] = today.isoformat()
        context["today_label"] = f"{today:%A} {today.day} {today:%B}"
        context.update(self._verified_context(conversation))
        return context

    @tool
    def request_identity_check(self, conversation_id: str) -> dict[str, Any]:
        conversation = self._load(conversation_id)
        if conversation.identity is IdentityState.VERIFIED:
            return {"status": "ALREADY_VERIFIED"}
        if conversation.identity is IdentityState.FAILED:
            raise IdentityLocked("the identity check is locked for this conversation")
        conversation.pending_card = PendingCard(CardKind.IDENTITY_FORM)
        return {
            "status": "PENDING",
            "note": "The patient has been shown a date-of-birth form. You will be told the "
            "result. Never ask for the date of birth in chat.",
        }

    @tool
    def record_reason(
        self, conversation_id: str, reason_code: str, note: str = ""
    ) -> dict[str, Any]:
        conversation = self._load(conversation_id)
        code = ReasonCode(reason_code)
        conversation.reason = code
        conversation.reason_note = note.strip()[: self._config.reason_note_max_chars]
        payload: dict[str, Any] = {"reason_code": code.value, "note": conversation.reason_note}
        if conversation.appointment_id:
            appointment = self._scheduling.appointment(conversation.appointment_id)
            start = self._scheduling.slot_of(appointment).start
            payload["slot_type"] = appointment.type.value
            payload["part_of_day"] = "morning" if start.hour < 12 else "afternoon"
        self._bus.emit(EventType.REASON_RECORDED, self._ctx(conversation), **payload)
        return {"reason_code": code.value}

    @tool
    def escalate(
        self, conversation_id: str, category: str, summary: str, suggested_action: str
    ) -> dict[str, Any]:
        conversation = self._load(conversation_id)
        chosen = EscalationCategory(category)
        if chosen is EscalationCategory.IDENTITY_FAILED:
            raise NotPermitted("identity failures are raised by the system only")
        escalation = self._handover.escalate(
            conversation, chosen, summary, suggested_action, Actor.AGENT
        )
        return {
            "escalation_id": escalation.id,
            "conversation": conversation.status.value,
            "note": "A person has been told. Do not answer the escalated matter yourself.",
        }

    @tool
    def end_conversation(self, conversation_id: str, outcome: str) -> dict[str, Any]:
        conversation = self._load(conversation_id)
        final = Outcome(outcome)
        # The conversation refuses an outcome that is not what its tools did.
        conversation.close_by_agent(final)
        self._bus.emit(
            EventType.OUTREACH_COMPLETED,
            self._ctx(conversation),
            outcome=final.value,
            purpose=conversation.purpose.value,
        )
        return {"outcome": final.value}

    # --- helpers -------------------------------------------------------------

    def _load(self, conversation_id: str, *, verified: bool = False) -> Conversation:
        conversation = self._conversations.get(conversation_id)
        conversation.require_active()
        if conversation.purpose is not self.purpose:
            raise RuleViolation("this tool does not apply to this conversation")
        if verified:
            conversation.require_verified()
        return conversation

    def _ctx(self, conversation: Conversation) -> Ctx:
        return Ctx(Actor.AGENT, conversation.id, conversation.run_id)

    def _disclose(self, conversation: Conversation, fields: list[str]) -> None:
        """Audit the first time appointment details leave the system in a conversation."""
        if conversation.details_disclosed:
            return
        conversation.details_disclosed = True
        self._bus.emit(EventType.DETAILS_DISCLOSED, self._ctx(conversation), fields=fields)

    def _verified_context(self, conversation: Conversation) -> dict[str, Any]:
        raise NotImplementedError

    def _prep_type(self, appointment: Appointment) -> SlotType | None:
        """The kind of visit the patient has to prepare for: the visit itself, or the
        breathing test booked with it."""
        if self._config.slot_rules[appointment.type].prep_required:
            return appointment.type
        test = self._scheduling.paired_test_of(appointment.id)
        if test is not None and self._config.slot_rules[test.type].prep_required:
            return test.type
        return None

    def _paired_test_view(self, appointment: Appointment) -> dict[str, Any]:
        """The breathing test that goes with a new patient's visit, as the agent may know
        it: when it is, or that the clinic team still has to arrange one."""
        test = self._scheduling.paired_test_of(appointment.id)
        start = self._scheduling.slot_of(test).start if test else None
        return {
            "paired_test_start_label": when_label(start) if start else None,
            "test_to_arrange": appointment.test_to_arrange,
        }

    def _show_warning(
        self,
        conversation: Conversation,
        slot_id: str,
        warning: PolicyWarning,
        applies: frozenset[PolicyWarning],
    ) -> dict[str, Any]:
        if warning not in applies:
            raise RuleViolation("that slot does not carry this warning")
        if warning in conversation.acknowledged_for(slot_id):
            return {"status": "ALREADY_ACKNOWLEDGED"}
        conversation.pending_card = PendingCard(CardKind.WARNING, slot_id, warning)
        self._bus.emit(
            EventType.POLICY_WARNING_SHOWN,
            self._ctx(conversation),
            slot_id=slot_id,
            warning=warning.value,
        )
        return {
            "status": "PENDING",
            "note": "The patient has been shown the clinic's warning with two buttons. Wait "
            "for their choice. You cannot accept it for them.",
        }

    def _slot_view(self, item: RankedSlot) -> dict[str, Any]:
        warning = next(iter(sorted(item.warnings)), None)
        return {
            "slot_id": item.slot.id,
            "start": item.slot.start.isoformat(),
            "start_label": when_label(item.slot.start),
            "why": item.why.value,
            "why_text": WHY_TEXT[item.why],
            "warning": warning.value if warning else None,
        }


class OutreachTools(ConversationTools):
    """Tools for a conversation about an appointment that is at risk."""

    purpose = Purpose.OUTREACH

    @tool
    def confirm_appointment(self, conversation_id: str) -> dict[str, Any]:
        conversation = self._load(conversation_id, verified=True)
        conversation.require_answer()
        appointment_id = self._appointment_id(conversation)
        self._scheduling.confirm(appointment_id, self._ctx(conversation))
        conversation.record_result(Outcome.CONFIRMED)
        appointment = self._scheduling.appointment(appointment_id)
        return {
            "status": appointment.status.value,
            "prep_required": self._prep_type(appointment) is not None,
        }

    @tool
    def find_alternatives(
        self,
        conversation_id: str,
        date_from: str | None = None,
        date_to: str | None = None,
        time_of_day: str = "any",
        requested_start: str | None = None,
    ) -> dict[str, Any]:
        conversation = self._load(conversation_id, verified=True)
        appointment = self._scheduling.appointment(self._appointment_id(conversation))
        current = self._scheduling.slot_of(appointment)
        today = self._clock.now().date()
        window = timedelta(days=self._config.alternatives_window_days)
        ranked = self._scheduling.alternatives(
            appointment.id,
            date_from=date.fromisoformat(date_from) if date_from else today,
            date_to=(
                date.fromisoformat(date_to)
                if date_to
                else max(current.start.date(), today) + window
            ),
            time_of_day=TimeOfDay(time_of_day),
            requested_start=_parse_moment(requested_start) if requested_start else None,
        )
        conversation.offer_slots(item.slot.id for item in ranked)
        self._disclose(conversation, ["type"])
        rules = self._config.slot_rules[appointment.type]
        return {
            "appointment_type": TYPE_LABELS[appointment.type],
            "duration_minutes": rules.minutes,
            # For this visit on the day it is booked for now, not for the times listed.
            "video_allowed": self._scheduling.why_not_video(appointment.id) is None,
            "alternatives": [self._slot_view(item) for item in ranked],
        }

    @tool
    def request_acknowledgement(
        self, conversation_id: str, slot_id: str, warning: str
    ) -> dict[str, Any]:
        conversation = self._load(conversation_id, verified=True)
        conversation.require_offered(slot_id)
        chosen = PolicyWarning(warning)
        applies = self._scheduling.warnings_for(self._appointment_id(conversation), slot_id)
        return self._show_warning(conversation, slot_id, chosen, applies)

    @tool
    def hold_slot(self, conversation_id: str, slot_id: str) -> dict[str, Any]:
        conversation = self._load(conversation_id, verified=True)
        conversation.require_free_to_change()
        conversation.require_shown(slot_id)
        conversation.require_answer()
        slot = self._scheduling.hold(
            self._appointment_id(conversation),
            slot_id,
            conversation.acknowledged_for(slot_id),
            self._ctx(conversation),
        )
        assert slot.hold is not None
        return {
            "slot_id": slot.id,
            "start_label": when_label(slot.start),
            "held_until": slot.hold.expires_at.isoformat(),
        }

    @tool
    def reschedule(self, conversation_id: str, slot_id: str) -> dict[str, Any]:
        conversation = self._load(conversation_id, verified=True)
        conversation.require_free_to_change()
        conversation.require_shown(slot_id)
        conversation.require_answer()
        appointment_id = self._appointment_id(conversation)
        was_video = self._scheduling.appointment(appointment_id).modality is Modality.VIDEO
        new_slot = self._scheduling.reschedule(
            appointment_id,
            slot_id,
            conversation.acknowledged_for(slot_id),
            self._ctx(conversation),
        )
        conversation.record_result(Outcome.RESCHEDULED)
        self._disclose(conversation, ["type", "start", "modality"])
        appointment = self._scheduling.appointment(appointment_id)
        moved = {
            "status": appointment.status.value,
            "new_start": new_slot.start.isoformat(),
            "new_start_label": when_label(new_slot.start),
            "prep_required": self._prep_type(appointment) is not None,
            "late_new_patient": appointment.late_new_patient,
            "modality": appointment.modality.value,
            **self._paired_test_view(appointment),
        }
        if was_video and appointment.modality is not Modality.VIDEO:
            moved["note"] = BACK_IN_PERSON_NOTE.format(days=self._config.video_follow_up_days)
        return moved

    @tool
    def convert_to_video(self, conversation_id: str) -> dict[str, Any]:
        conversation = self._load(conversation_id, verified=True)
        conversation.require_free_to_change()
        conversation.require_answer()
        appointment_id = self._appointment_id(conversation)
        self._scheduling.convert_to_video(appointment_id, self._ctx(conversation))
        conversation.record_result(Outcome.CONVERTED_TO_VIDEO)
        return {"modality": self._scheduling.appointment(appointment_id).modality.value}

    @tool
    def get_prep_instructions(self, conversation_id: str) -> dict[str, Any]:
        conversation = self._load(conversation_id, verified=True)
        appointment = self._scheduling.appointment(self._appointment_id(conversation))
        prep_type = self._prep_type(appointment)
        text = self._texts.prep(prep_type, conversation.language) if prep_type else None
        if text is None:
            return {"required": False}
        self._disclose(conversation, ["type"])
        return {
            "required": True,
            "text": text,
            "instruction": "Send this text to the patient word for word. Add no clinical advice.",
        }

    # --- helpers -------------------------------------------------------------

    def _appointment_id(self, conversation: Conversation) -> str:
        if conversation.appointment_id is None:
            raise RuleViolation("this conversation has no appointment")
        return conversation.appointment_id

    def _verified_context(self, conversation: Conversation) -> dict[str, Any]:
        appointment = self._scheduling.appointment(self._appointment_id(conversation))
        slot = self._scheduling.slot_of(appointment)
        rules = self._config.slot_rules[appointment.type]
        self._disclose(conversation, ["type", "start", "modality"])
        return {
            "appointment": {
                "type": appointment.type.value,
                "type_label": TYPE_LABELS[appointment.type],
                "start": slot.start.isoformat(),
                "start_label": when_label(slot.start),
                "duration_minutes": rules.minutes,
                "modality": appointment.modality.value,
                "status": appointment.status.value,
                "is_new_patient": appointment.is_new_patient,
                "prep_required": self._prep_type(appointment) is not None,
                # For this visit on the day it is booked for now.
                "video_allowed": self._scheduling.why_not_video(appointment.id) is None,
                **self._paired_test_view(appointment),
            },
            "signals": [signal.value for signal in self._risk.signals_for(appointment.id)],
            "offered": self._offered(conversation, appointment.id),
        }

    def _offered(self, conversation: Conversation, appointment_id: str) -> list[dict[str, Any]]:
        """The slots this conversation was offered and can still book, earliest first.

        The agent keeps nothing between turns. This is how a later turn finds the
        slot the patient chose from an earlier list, without searching again.
        """
        views = []
        for slot in self._scheduling.still_bookable(appointment_id, conversation.offered_slot_ids):
            warnings = self._scheduling.warnings_for(appointment_id, slot.id)
            warning = next(iter(sorted(warnings)), None)
            views.append(
                {
                    "slot_id": slot.id,
                    "start": slot.start.isoformat(),
                    "start_label": when_label(slot.start),
                    "warning": warning.value if warning else None,
                    "warning_accepted": bool(warning)
                    and warning in conversation.acknowledged_for(slot.id),
                }
            )
        return views


class BackfillTools(ConversationTools):
    """Tools for a conversation that offers a freed slot to a waitlist patient."""

    purpose = Purpose.BACKFILL

    @tool
    def get_offer(self, conversation_id: str) -> dict[str, Any]:
        conversation = self._load(conversation_id, verified=True)
        offer = self._backfill.offer(self._offer_id(conversation))
        slot = self._scheduling.slot(offer.slot_id)
        warning = next(iter(sorted(self._backfill.warnings_for_offer(offer.id))), None)
        self._disclose(conversation, ["type", "start"])
        return {
            "status": offer.status.value,
            "expires_at": offer.expires_at.isoformat(),
            "slot": {
                "type": slot.type.value,
                "type_label": TYPE_LABELS[slot.type],
                "start": slot.start.isoformat(),
                "start_label": when_label(slot.start),
                "duration_minutes": slot.minutes,
            },
            "warning": warning.value if warning else None,
        }

    @tool
    def request_acknowledgement(self, conversation_id: str, warning: str) -> dict[str, Any]:
        conversation = self._load(conversation_id, verified=True)
        offer = self._backfill.offer(self._offer_id(conversation))
        applies = self._backfill.warnings_for_offer(offer.id)
        return self._show_warning(conversation, offer.slot_id, PolicyWarning(warning), applies)

    @tool
    def accept_offer(self, conversation_id: str) -> dict[str, Any]:
        conversation = self._load(conversation_id, verified=True)
        conversation.require_free_to_change()
        conversation.require_answer()
        offer = self._backfill.offer(self._offer_id(conversation))
        appointment = self._backfill.accept(
            offer.id, conversation.acknowledged_for(offer.slot_id), self._ctx(conversation)
        )
        conversation.appointment_id = appointment.id
        conversation.record_result(Outcome.OFFER_ACCEPTED)
        slot = self._scheduling.slot(offer.slot_id)
        return {
            "status": "BOOKED",
            "start_label": when_label(slot.start),
            "prep_required": self._prep_type(appointment) is not None,
            **self._paired_test_view(appointment),
        }

    @tool
    def decline_offer(self, conversation_id: str, reason: str = "") -> dict[str, Any]:
        conversation = self._load(conversation_id)
        conversation.require_free_to_change()
        conversation.require_answer()
        conversation.reason_note = reason.strip()[: self._config.reason_note_max_chars]
        self._backfill.decline(self._offer_id(conversation), self._ctx(conversation))
        conversation.record_result(Outcome.OFFER_DECLINED)
        return {"status": "DECLINED"}

    def _offer_id(self, conversation: Conversation) -> str:
        if conversation.offer_id is None:
            raise RuleViolation("this conversation has no offer")
        return conversation.offer_id

    def _verified_context(self, conversation: Conversation) -> dict[str, Any]:
        return {"note": "Call get_offer for the slot on offer."}


def _parse_moment(value: str) -> datetime:
    moment = datetime.fromisoformat(value)
    return moment if moment.tzinfo else moment.replace(tzinfo=CLINIC_TZ)
