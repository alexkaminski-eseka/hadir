"""Domain errors.

Each error carries a machine-readable ``code``. Agent tools return that code, so
the model can react to a refusal without seeing any internals.
"""

from __future__ import annotations


class DomainError(Exception):
    code = "DOMAIN_ERROR"

    def __init__(self, message: str = "") -> None:
        super().__init__(message or self.code)


class RuleViolation(DomainError):
    """The clinic's rules do not allow this operation."""

    code = "RULE_VIOLATION"


class VideoNotAllowed(DomainError):
    """This visit cannot be a video visit. The message says why."""

    code = "VIDEO_NOT_ALLOWED"


class HoldExpired(DomainError):
    """The hold on a slot ran out before it was booked."""

    code = "HOLD_EXPIRED"


class NotVerified(DomainError):
    """The patient has not passed the identity check."""

    code = "NOT_VERIFIED"


class IdentityLocked(DomainError):
    """The identity check failed too many times."""

    code = "IDENTITY_LOCKED"


class WarningNotAcknowledged(DomainError):
    """The slot carries a clinic warning the patient has not accepted."""

    code = "WARNING_NOT_ACKNOWLEDGED"


class NotOffered(DomainError):
    """The slot was never offered in this conversation."""

    code = "NOT_OFFERED"


class NotYetShown(DomainError):
    """The slot was first offered in this turn, so the patient has not seen it."""

    code = "NOT_YET_SHOWN"


class PatientHasNotAnswered(DomainError):
    """The patient has not written or tapped an answer since the agent's last message."""

    code = "PATIENT_HAS_NOT_ANSWERED"


class WaitingForAPerson(DomainError):
    """Someone other than the patient may be writing, and no person has looked yet."""

    code = "WAITING_FOR_A_PERSON"


class OfferNotPending(DomainError):
    """The waitlist offer was already answered or has expired."""

    code = "OFFER_NOT_PENDING"


class ConversationNotActive(DomainError):
    """The conversation is paused for a person, or closed."""

    code = "CONVERSATION_NOT_ACTIVE"


class NotPermitted(DomainError):
    """This actor may not do this."""

    code = "NOT_PERMITTED"


class NotFound(DomainError):
    code = "NOT_FOUND"
