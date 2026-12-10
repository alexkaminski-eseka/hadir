"""A seeded clinic for application-level tests, plus helpers that act as the patient."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from hadir import seeding
from hadir.config import ClinicConfig
from hadir.core import Core, build_core
from hadir.engagement.domain.conversation import Conversation
from hadir.risk.adapters.local_lr import LocalLogisticScorer
from hadir.scheduling.domain.appointment import Appointment
from hadir.scheduling.domain.slot import Slot
from hadir.scheduling.domain.slot_types import SlotType
from hadir.seeding import SeedData
from hadir.shared.clock import FakeClock
from tests.builders import CLINIC_DAY, NOW, at

# A frozen copy of the placeholder model, so `make train` never changes test results.
FIXTURE_MODEL = Path(__file__).parent / "fixtures" / "risk_lr_fixture.json"
NEXT_DAY = CLINIC_DAY + timedelta(days=1)
WRONG_DOB = date(1900, 1, 1)


@dataclass
class World:
    core: Core
    data: SeedData
    clock: FakeClock

    # --- lookups -------------------------------------------------------------

    def dob(self, patient_id: str) -> date:
        return next(p.date_of_birth for p in self.data.patients if p.id == patient_id)

    def slot_of(self, appointment: Appointment) -> Slot:
        return self.core.slots.get(appointment.slot_id)

    def demo_appointment(self, slot_type: SlotType) -> Appointment:
        return next(
            self.core.appointments.get(appointment_id)
            for appointment_id in self.data.demo_appointment_ids
            if self.core.appointments.get(appointment_id).type is slot_type
        )

    def appointment_at(self, slot_type: SlotType, hour: int, minute: int = 0) -> Appointment:
        start = at(CLINIC_DAY, hour, minute)
        return next(
            a
            for a in self.core.appointments.all()
            if a.type is slot_type and self.slot_of(a).start == start
        )

    def open_slot(self, slot_type: SlotType, day: date, hour: int, minute: int = 0) -> Slot:
        start = at(day, hour, minute)
        return next(s for s in self.core.slots.all() if s.type is slot_type and s.start == start)

    def backfill_conversation_for(self, slot_id: str) -> Conversation:
        offer = next(o for o in reversed(self.core.offers.all()) if o.slot_id == slot_id)
        conversation = self.core.engagement.for_offer(offer.id)
        assert conversation is not None
        return conversation

    # --- acting as the patient ----------------------------------------------

    def start(self, appointment: Appointment) -> Conversation:
        return self.core.engagement.start_outreach(appointment.id, run_id="run-test")

    def verify(self, conversation: Conversation) -> None:
        """Pass the identity check the way a patient would: through the form."""
        tools = (
            self.core.outreach_tools if conversation.appointment_id else self.core.backfill_tools
        )
        assert tools.request_identity_check(conversation.id)["ok"]
        result = self.core.patient.submit_identity(
            conversation.id, self.dob(conversation.patient_id)
        )
        assert result["identity"] == "VERIFIED"

    def patient_writes(self, conversation: Conversation) -> None:
        """The patient sends a message. It passes the gate every inbound message passes."""
        assert self.core.engagement.accept_inbound(conversation.id).reply is None

    def agent_replies(self, conversation: Conversation) -> None:
        """The agent's messages go out, which ends its turn."""
        self.core.engagement.agent_replied(conversation.id)

    def next_turn(self, conversation: Conversation) -> None:
        """The agent's reply goes out and the patient answers it."""
        self.agent_replies(conversation)
        self.patient_writes(conversation)

    def start_verified(self, appointment: Appointment) -> Conversation:
        """A conversation past the identity check, in which the patient has just answered."""
        conversation = self.start(appointment)
        self.verify(conversation)
        self.next_turn(conversation)
        return conversation

    def moves_to_the_first_alternative(self, conversation: Conversation) -> str:
        """The patient is shown other times and takes the first. Returns the slot left free."""
        tools = self.core.outreach_tools
        assert conversation.appointment_id is not None
        freed_slot_id = self.core.appointments.get(conversation.appointment_id).slot_id
        slot_id = tools.find_alternatives(conversation.id)["alternatives"][0]["slot_id"]
        self.next_turn(conversation)
        assert tools.hold_slot(conversation.id, slot_id)["ok"]
        assert tools.reschedule(conversation.id, slot_id)["ok"]
        return freed_slot_id


def make_world(config: ClinicConfig | None = None) -> World:
    clock = FakeClock(NOW)
    core = build_core(
        clock=clock, scorer=LocalLogisticScorer.from_file(clock, FIXTURE_MODEL), config=config
    )
    data = seeding.generate(CLINIC_DAY, booked_at=NOW, config=config)
    seeding.load(core, data)
    return World(core=core, data=data, clock=clock)
