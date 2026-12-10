"""Domain events, the append-only event log, and the in-process event bus.

Every state change in the application layer emits an event. The log is the audit
trail, and the ledger and metrics are computed from it.

The bus is synchronous on purpose: handlers only do in-memory domain work.
Anything slow (an LLM conversation, for example) is started by whoever listens,
not run inside a handler.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any, Protocol

from hadir.shared.clock import Clock
from hadir.shared.ids import new_id


class Actor(StrEnum):
    AGENT = "agent"
    PATIENT = "patient"
    COORDINATOR = "coordinator"
    SYSTEM = "system"


class EventType(StrEnum):
    DAY_LOADED = "DayLoaded"
    APPOINTMENT_SCORED = "AppointmentScored"
    APPOINTMENT_FLAGGED_AT_RISK = "AppointmentFlaggedAtRisk"
    OUTREACH_STARTED = "OutreachStarted"
    IDENTITY_VERIFIED = "IdentityVerified"
    IDENTITY_FAILED = "IdentityFailed"
    DETAILS_DISCLOSED = "DetailsDisclosed"
    APPOINTMENT_CONFIRMED = "AppointmentConfirmed"
    SLOT_HELD = "SlotHeld"
    HOLD_EXPIRED = "HoldExpired"
    POLICY_WARNING_SHOWN = "PolicyWarningShown"
    POLICY_WARNING_ACKNOWLEDGED = "PolicyWarningAcknowledged"
    APPOINTMENT_RESCHEDULED = "AppointmentRescheduled"
    APPOINTMENT_CONVERTED_TO_VIDEO = "AppointmentConvertedToVideo"
    APPOINTMENT_CANCELLED = "AppointmentCancelled"
    SLOT_FREED = "SlotFreed"
    PAIRED_TEST_BOOKED = "PairedTestBooked"
    PAIRED_TEST_MOVED = "PairedTestMoved"
    PAIRED_TEST_RELEASED = "PairedTestReleased"
    REASON_RECORDED = "ReasonRecorded"
    OFFER_MADE = "OfferMade"
    OFFER_ACCEPTED = "OfferAccepted"
    OFFER_DECLINED = "OfferDeclined"
    OFFER_EXPIRED = "OfferExpired"
    GUARD_TRIGGERED = "GuardTriggered"
    ESCALATION_RAISED = "EscalationRaised"
    ESCALATION_RESOLVED = "EscalationResolved"
    CONVERSATION_PAUSED = "ConversationPaused"
    CONVERSATION_RESUMED = "ConversationResumed"
    OUTREACH_COMPLETED = "OutreachCompleted"
    INSIGHT_PROPOSED = "InsightProposed"


@dataclass(frozen=True)
class Ctx:
    """Who is acting, and in which conversation and run. Stamped on every event."""

    actor: Actor
    conversation_id: str | None = None
    run_id: str | None = None


SYSTEM = Ctx(Actor.SYSTEM)


@dataclass(frozen=True)
class Event:
    type: EventType
    actor: Actor
    occurred_at: datetime
    payload: dict[str, Any] = field(default_factory=dict)
    conversation_id: str | None = None
    run_id: str | None = None
    event_id: str = field(default_factory=lambda: new_id("evt"))


class EventLog(Protocol):
    def append(self, event: Event) -> None: ...

    def all(self) -> list[Event]: ...


class InMemoryEventLog:
    """Event log for tests and evals."""

    def __init__(self) -> None:
        self._events: list[Event] = []

    def append(self, event: Event) -> None:
        json.dumps(event.payload)  # payloads must be plain JSON, as in the SQLite log
        self._events.append(event)

    def all(self) -> list[Event]:
        return list(self._events)


class SqliteEventLog:
    """Persistent event log.

    It is append-only at two levels: this class has no update or delete method,
    and database triggers reject both even from other code.
    """

    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS events (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        event_id TEXT NOT NULL UNIQUE,
        type TEXT NOT NULL,
        actor TEXT NOT NULL,
        occurred_at TEXT NOT NULL,
        conversation_id TEXT,
        run_id TEXT,
        payload TEXT NOT NULL
    );
    CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
    BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;
    CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
    BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;
    """

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._db = connection
        self._db.executescript(self._SCHEMA)
        self._db.commit()

    def append(self, event: Event) -> None:
        self._db.execute(
            "INSERT INTO events (event_id, type, actor, occurred_at, conversation_id, run_id,"
            " payload) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                event.event_id,
                event.type.value,
                event.actor.value,
                event.occurred_at.isoformat(),
                event.conversation_id,
                event.run_id,
                json.dumps(event.payload),
            ),
        )
        self._db.commit()

    def all(self) -> list[Event]:
        rows = self._db.execute(
            "SELECT event_id, type, actor, occurred_at, conversation_id, run_id, payload"
            " FROM events ORDER BY seq"
        ).fetchall()
        return [
            Event(
                event_id=row[0],
                type=EventType(row[1]),
                actor=Actor(row[2]),
                occurred_at=datetime.fromisoformat(row[3]),
                conversation_id=row[4],
                run_id=row[5],
                payload=json.loads(row[6]),
            )
            for row in rows
        ]


Handler = Callable[[Event], None]


class EventBus:
    """Writes each event to the log, then hands it to the subscribers.

    A handler that raises stops the publish. Hiding a failed subscriber would
    hide a broken rule, so errors surface where they happen.
    """

    def __init__(self, log: EventLog, clock: Clock) -> None:
        self._log = log
        self._clock = clock
        self._handlers: list[tuple[frozenset[EventType], Handler]] = []
        self._settled: Callable[[], object] | None = None

    def after_each(self, settled: Callable[[], object]) -> None:
        """Call ``settled`` once an event is logged and every subscriber has handled it.

        A stored clinic writes its changed aggregates there. It is not a subscriber:
        it must come after all of them, whenever they subscribed.
        """
        self._settled = settled

    def subscribe(self, handler: Handler, *types: EventType) -> None:
        """Subscribe to the given event types, or to everything if none are given."""
        self._handlers.append((frozenset(types), handler))

    @property
    def subscriber_count(self) -> int:
        return len(self._handlers)

    def unsubscribe(self, handler: Handler) -> None:
        self._handlers = [(types, known) for types, known in self._handlers if known != handler]

    def emit(self, type_: EventType, ctx: Ctx, **payload: Any) -> Event:
        event = Event(
            type=type_,
            actor=ctx.actor,
            occurred_at=self._clock.now(),
            payload=payload,
            conversation_id=ctx.conversation_id,
            run_id=ctx.run_id,
        )
        self.publish(event)
        return event

    def publish(self, event: Event) -> None:
        self._log.append(event)
        for types, handler in list(self._handlers):
            if not types or event.type in types:
                handler(event)
        if self._settled is not None:
            self._settled()


def events_of(log: EventLog, *types: EventType) -> list[Event]:
    wanted = set(types)
    return [event for event in log.all() if event.type in wanted]
