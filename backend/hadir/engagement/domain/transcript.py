"""What was said in each conversation.

The transcript is kept apart from the event log. Events carry facts about what
happened and are streamed to the coordinator's screen; message text stays here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from hadir.shared.clock import Clock


class Role(StrEnum):
    PATIENT = "patient"
    AGENT = "agent"
    CLINIC = "clinic"  # a fixed, clinic-authored reply sent without the agent
    SYSTEM = "system"  # a note for the agent only; the patient never sees it


PATIENT_VISIBLE = (Role.PATIENT, Role.AGENT, Role.CLINIC)


@dataclass(frozen=True)
class Message:
    seq: int
    conversation_id: str
    role: Role
    text: str
    at: datetime


class Transcript:
    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self._messages: list[Message] = []

    def append(self, conversation_id: str, role: Role, text: str) -> Message:
        message = Message(
            seq=len(self._messages) + 1,
            conversation_id=conversation_id,
            role=role,
            text=text,
            at=self._clock.now(),
        )
        self._messages.append(message)
        return message

    def all(self, conversation_id: str) -> list[Message]:
        """Everything, including notes to the agent. For the agent and the coordinator."""
        return [m for m in self._messages if m.conversation_id == conversation_id]

    def for_patient(self, conversation_id: str, after: int = 0) -> list[Message]:
        """What the patient's screen shows, optionally only what is new."""
        return [m for m in self.all(conversation_id) if m.role in PATIENT_VISIBLE and m.seq > after]
