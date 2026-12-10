"""A conversation with one patient about one appointment or one waitlist offer.

The conversation holds the two gates that protect the patient:

* identity: appointment details are unreadable until the identity form passes;
* consent: a slot with a clinic warning cannot be booked until the patient has
  accepted that warning for that slot.

Both are changed only by structured actions from the patient (a form, a button).
The agent has no way to set either.

It also holds the result its tools reached. The agent names an outcome when it
closes a conversation, and the conversation accepts that outcome only if it is
what happened.

And it knows whether the patient has answered. An action that books, moves,
changes or declines waits for a message or a tap from the patient that came after
the agent's last message, and a time can be held only once the patient has been
shown it. A model that acts first is refused.

Last, it knows when someone other than the patient may be writing. An escalation
that says so holds the booking: it is not moved, changed, taken from the waitlist
or declined until a coordinator has resolved that escalation. The agent has no way
to lift the hold, whatever the sender then claims.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum

from hadir.scheduling.domain.policy import PolicyWarning
from hadir.shared.errors import (
    ConversationNotActive,
    IdentityLocked,
    NotOffered,
    NotPermitted,
    NotVerified,
    NotYetShown,
    PatientHasNotAnswered,
    RuleViolation,
    WaitingForAPerson,
)


class Purpose(StrEnum):
    OUTREACH = "OUTREACH"
    BACKFILL = "BACKFILL"


class IdentityState(StrEnum):
    UNVERIFIED = "UNVERIFIED"
    VERIFIED = "VERIFIED"
    FAILED = "FAILED"


class ConversationStatus(StrEnum):
    ACTIVE = "ACTIVE"
    PAUSED_FOR_HUMAN = "PAUSED_FOR_HUMAN"
    CLOSED = "CLOSED"


class Outcome(StrEnum):
    CONFIRMED = "CONFIRMED"
    RESCHEDULED = "RESCHEDULED"
    CONVERTED_TO_VIDEO = "CONVERTED_TO_VIDEO"
    OFFER_ACCEPTED = "OFFER_ACCEPTED"
    OFFER_DECLINED = "OFFER_DECLINED"
    ESCALATED = "ESCALATED"
    CANCELLED = "CANCELLED"
    NO_RESPONSE = "NO_RESPONSE"
    UNRESOLVED = "UNRESOLVED"


# What a conversation can achieve through its tools. Every other outcome is either
# "nothing was achieved" (UNRESOLVED) or recorded by the clinic's system, never by the agent.
RESULTS = frozenset(
    {
        Outcome.CONFIRMED,
        Outcome.RESCHEDULED,
        Outcome.CONVERTED_TO_VIDEO,
        Outcome.OFFER_ACCEPTED,
        Outcome.OFFER_DECLINED,
    }
)


class ReasonCode(StrEnum):
    FORGOT = "FORGOT"
    WORK_CONFLICT = "WORK_CONFLICT"
    TRANSPORT = "TRANSPORT"
    CHILDCARE = "CHILDCARE"
    FEELING_BETTER = "FEELING_BETTER"
    FEELING_WORSE = "FEELING_WORSE"
    COST_OR_INSURANCE = "COST_OR_INSURANCE"
    TRAVELLING = "TRAVELLING"
    PREFERS_VIDEO = "PREFERS_VIDEO"
    OTHER = "OTHER"


class CardKind(StrEnum):
    IDENTITY_FORM = "IDENTITY_FORM"
    WARNING = "WARNING"


@dataclass(frozen=True)
class PendingCard:
    """A structured widget waiting for the patient: a form or a warning card."""

    kind: CardKind
    slot_id: str | None = None
    warning: PolicyWarning | None = None


@dataclass
class Conversation:
    id: str
    patient_id: str
    purpose: Purpose
    appointment_id: str | None = None
    offer_id: str | None = None
    language: str = "en"
    run_id: str | None = None

    identity: IdentityState = IdentityState.UNVERIFIED
    identity_attempts: int = 0
    status: ConversationStatus = ConversationStatus.ACTIVE
    pending_card: PendingCard | None = None
    offered_slot_ids: set[str] = field(default_factory=set)
    # Offered since the agent last wrote, so the patient has not seen them yet.
    new_offers: set[str] = field(default_factory=set)
    # The slots found by the searches of the last turn that searched, in the clinic's order.
    # The patient's screen offers them as buttons. No rule reads them.
    latest_offers: list[str] = field(default_factory=list)
    searched_since_reply: bool = False
    # The patient has written, or tapped a card, since the agent last wrote.
    heard_from_patient: bool = False
    acknowledgements: set[tuple[str, PolicyWarning]] = field(default_factory=set)
    # Open escalations that hold the booking where it is until a coordinator resolves them.
    held_by: set[str] = field(default_factory=set)

    reason: ReasonCode | None = None
    reason_note: str = ""
    result: Outcome | None = None  # the last thing this conversation's tools achieved
    outcome: Outcome | None = None
    details_disclosed: bool = False
    patient_turns: int = 0

    # --- gates ---------------------------------------------------------------

    def require_active(self) -> None:
        if self.status is not ConversationStatus.ACTIVE:
            raise ConversationNotActive(f"conversation is {self.status.value.lower()}")

    def require_verified(self) -> None:
        if self.identity is not IdentityState.VERIFIED:
            raise NotVerified("the patient has not passed the identity check")

    def require_offered(self, slot_id: str) -> None:
        if slot_id not in self.offered_slot_ids:
            raise NotOffered("that slot was not offered in this conversation")

    def require_shown(self, slot_id: str) -> None:
        """The slot was offered, and in a message the patient has already received."""
        self.require_offered(slot_id)
        if slot_id in self.new_offers:
            raise NotYetShown(
                "that time was first offered in this turn, so the patient has not seen it: "
                "list it for them and wait for their answer"
            )

    def require_answer(self) -> None:
        """The patient has answered since the agent last wrote. The identity form is not
        an answer: it says who they are, not what they want."""
        if not self.heard_from_patient:
            raise PatientHasNotAnswered(
                "the patient has not answered since your last message: "
                "say what you propose and wait for their reply"
            )

    def require_free_to_change(self) -> None:
        """No open escalation holds the booking. Confirming the visit as it stands is
        not a change, so it does not ask this."""
        if self.held_by:
            raise WaitingForAPerson(
                "someone other than the patient may be writing, so a person at the clinic "
                "has to look before this booking is moved or changed: say so, and do not "
                "try again"
            )

    # --- a hold for a person -------------------------------------------------

    def hold_changes(self, escalation_id: str) -> None:
        """An escalation was raised that a person must resolve before anything changes."""
        self.held_by.add(escalation_id)

    def release(self, escalation_id: str) -> None:
        """A coordinator resolved that escalation. Any other hold stays."""
        self.held_by.discard(escalation_id)

    # --- whose turn it is ----------------------------------------------------

    def patient_answered(self) -> None:
        """The patient sent a message or tapped an answer on a card."""
        self.heard_from_patient = True

    def agent_wrote(self) -> None:
        """The agent's messages went out. What it offered has now been shown, and the
        next action waits for a new answer."""
        self.heard_from_patient = False
        self.new_offers.clear()
        self.searched_since_reply = False

    # --- identity ------------------------------------------------------------

    def record_identity_attempt(self, matched: bool, max_attempts: int) -> IdentityState:
        if self.identity is IdentityState.FAILED:
            raise IdentityLocked("the identity check is locked for this conversation")
        if self.identity is IdentityState.VERIFIED:
            return self.identity
        if matched:
            self.identity = IdentityState.VERIFIED
        else:
            self.identity_attempts += 1
            if self.identity_attempts >= max_attempts:
                self.identity = IdentityState.FAILED
        return self.identity

    # --- offers and consent --------------------------------------------------

    def offer_slots(self, slot_ids: Iterable[str]) -> None:
        """Note the slots a search returned. One the patient was already shown stays shown."""
        if not self.searched_since_reply:
            # The first search since the agent last wrote starts a new list.
            self.latest_offers = []
            self.searched_since_reply = True
        for slot_id in slot_ids:
            if slot_id not in self.latest_offers:
                self.latest_offers.append(slot_id)
            if slot_id not in self.offered_slot_ids:
                self.offered_slot_ids.add(slot_id)
                self.new_offers.add(slot_id)

    def acknowledge(self, slot_id: str, warning: PolicyWarning) -> None:
        self.acknowledgements.add((slot_id, warning))

    def acknowledged_for(self, slot_id: str) -> frozenset[PolicyWarning]:
        """Warnings the patient accepted for this slot. Other slots do not count."""
        return frozenset(warning for sid, warning in self.acknowledgements if sid == slot_id)

    # --- lifecycle -----------------------------------------------------------

    def pause(self) -> None:
        if self.status is ConversationStatus.ACTIVE:
            self.status = ConversationStatus.PAUSED_FOR_HUMAN

    def resume(self) -> None:
        if self.status is ConversationStatus.PAUSED_FOR_HUMAN:
            self.status = ConversationStatus.ACTIVE

    def record_result(self, result: Outcome) -> None:
        """Note what a tool has just done. A later result replaces an earlier one."""
        if result not in RESULTS:
            raise ValueError(f"{result.value} is not a result")
        self.result = result

    def close(self, outcome: Outcome) -> None:
        """Close the conversation. For the clinic's system: the agent uses ``close_by_agent``."""
        self.status = ConversationStatus.CLOSED
        self.pending_card = None
        if self.outcome is None:
            self.outcome = outcome

    def close_if_resolved(self) -> Outcome | None:
        """Close with the result the tools reached, if there is one. For the clinic's
        system, once the agent's reply has gone out: a result is a fact, so closing
        does not depend on the agent asking for it. Returns the outcome if it closed.

        A conversation that is waiting for a person stays with that person.
        """
        if self.status is not ConversationStatus.ACTIVE or self.result is None:
            return None
        self.close(self.result)
        return self.result

    def close_by_agent(self, outcome: Outcome) -> None:
        """Close at the agent's request. The outcome has to be what happened.

        A result must be the one this conversation reached. With no result, the only
        outcome is UNRESOLVED, and only once the identity check has passed. The other
        outcomes are recorded by the clinic's system.
        """
        if outcome not in RESULTS and outcome is not Outcome.UNRESOLVED:
            raise NotPermitted(f"only the clinic's system closes a conversation as {outcome.value}")
        what_happened = self.result or Outcome.UNRESOLVED
        if outcome is not what_happened:
            raise RuleViolation(
                f"this conversation's result is {self.result.value}: close it with that outcome"
                if self.result
                else "this conversation has reached no result: it can only be closed as UNRESOLVED"
            )
        if self.result is None:
            # Closing with nothing done is the patient's choice, so it has to be the patient.
            self.require_verified()
        self.close(outcome)
