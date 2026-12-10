"""Wiring: build every service once and connect them.

This is the composition root. The API, the agent graphs, the simulator and the
tests all start from ``build_core``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from hadir.agents.planning import RunPlan, plan_run
from hadir.config import ClinicConfig
from hadir.coordinator import CoordinatorActions
from hadir.engagement.application.handover import Handover
from hadir.engagement.application.patient_actions import PatientActions
from hadir.engagement.application.service import EngagementService
from hadir.engagement.application.tokens import PatientTokens
from hadir.engagement.application.tools import BackfillTools, OutreachTools
from hadir.engagement.application.transcripts import transcript_for
from hadir.engagement.domain.conversation import Conversation
from hadir.engagement.domain.patients import InMemoryPatientDirectory
from hadir.engagement.domain.texts import ClinicTexts
from hadir.engagement.domain.transcript import Transcript
from hadir.oversight.application import EscalationService
from hadir.oversight.domain import Escalation
from hadir.oversight.projections.grid import SlotCard, build_grid
from hadir.oversight.projections.ledger import Ledger, build_ledger
from hadir.risk.adapters.local_lr import LocalLogisticScorer
from hadir.risk.application import RiskService
from hadir.risk.ports import RiskScorer
from hadir.scheduling.application.backfill import BackfillService
from hadir.scheduling.application.service import SchedulingService
from hadir.scheduling.domain.appointment import Appointment
from hadir.scheduling.domain.policy import SchedulingPolicy
from hadir.scheduling.domain.slot import Slot
from hadir.scheduling.domain.waitlist import Offer, WaitlistEntry
from hadir.shared.clock import Clock
from hadir.shared.events import Actor, Ctx, EventBus, EventLog, EventType, InMemoryEventLog
from hadir.shared.repository import InMemoryRepository
from hadir.shared.store import ClinicFile


@dataclass
class Core:
    config: ClinicConfig
    clock: Clock
    log: EventLog
    bus: EventBus
    policy: SchedulingPolicy
    texts: ClinicTexts

    slots: InMemoryRepository[Slot]
    appointments: InMemoryRepository[Appointment]
    waitlist: InMemoryRepository[WaitlistEntry]
    offers: InMemoryRepository[Offer]
    conversations: InMemoryRepository[Conversation]
    escalation_records: InMemoryRepository[Escalation]
    directory: InMemoryPatientDirectory
    transcript: Transcript

    scheduling: SchedulingService
    backfill: BackfillService
    escalations: EscalationService
    handover: Handover
    engagement: EngagementService
    risk: RiskService

    outreach_tools: OutreachTools
    backfill_tools: BackfillTools
    patient: PatientActions
    coordinator: CoordinatorActions
    tokens: PatientTokens
    # The file the clinic is kept in, if it is kept anywhere but memory.
    store: ClinicFile | None = None

    def save(self) -> None:
        """Write what has changed to the clinic's file. The event bus asks for this
        after every event, so this is for a change that no event follows."""
        if self.store is not None:
            self.store.flush()

    def close(self) -> None:
        """Save, and let go of the file. The clinic goes on in memory."""
        if self.store is not None:
            self.store.close()

    def prepare_run(self, clinic_date: date, run_id: str) -> RunPlan:
        """The deterministic start of a run: load the day, rank it, flag who is at risk."""
        ctx = Ctx(Actor.SYSTEM, run_id=run_id)
        todays = [
            appointment
            for appointment in self.appointments.all()
            if self.scheduling.slot_of(appointment).start.date() == clinic_date
        ]
        self.bus.emit(
            EventType.DAY_LOADED,
            ctx,
            date=clinic_date.isoformat(),
            appointment_count=len(todays),
            scored_by=self.risk.scorer_name,
        )
        plan = plan_run(todays, self.risk.score_for, self.config, self.clock.now())
        for contact in plan.at_risk:
            self.scheduling.flag_at_risk(contact.appointment_id, ctx)
        for appointment_id in plan.reserved_for_demo:
            self.scheduling.flag_at_risk(appointment_id, ctx)
        return plan

    def grid(self, day: date) -> list[SlotCard]:
        return build_grid(
            day,
            slots=self.slots,
            appointments=self.appointments,
            offers=self.offers,
            directory=self.directory,
        )

    def ledger(self, run_id: str | None = None) -> Ledger:
        return build_ledger(self.log.all(), self.config, run_id)


def build_core(
    *,
    clock: Clock,
    config: ClinicConfig | None = None,
    event_log: EventLog | None = None,
    directory: InMemoryPatientDirectory | None = None,
    scorer: RiskScorer | None = None,
    texts: ClinicTexts | None = None,
    store: ClinicFile | None = None,
) -> Core:
    """Build a clinic. With a ``store`` it is kept in that file, and a file that already
    holds a clinic gives that clinic back. Without one it lives in memory."""
    config = config or ClinicConfig()
    log = event_log or (store.event_log() if store else InMemoryEventLog())
    bus = EventBus(log, clock)
    if store is not None:
        bus.after_each(store.flush)
    directory = directory or InMemoryPatientDirectory()
    texts = texts or ClinicTexts()
    policy = SchedulingPolicy(
        clinic_close=config.clinic_close,
        rules=config.slot_rules,
        video_follow_up_days=config.video_follow_up_days,
    )

    def repository[T](name: str, kind: type[T]) -> InMemoryRepository[T]:
        return store.repository(name, kind) if store else InMemoryRepository(name)

    slots = repository("slot", Slot)
    appointments = repository("appointment", Appointment)
    waitlist = repository("waitlist entry", WaitlistEntry)
    offers = repository("offer", Offer)
    conversations = repository("conversation", Conversation)
    escalation_records = repository("escalation", Escalation)

    scheduling = SchedulingService(
        slots=slots, appointments=appointments, policy=policy, config=config, clock=clock, bus=bus
    )
    backfill = BackfillService(
        slots=slots,
        appointments=appointments,
        waitlist=waitlist,
        offers=offers,
        policy=policy,
        config=config,
        clock=clock,
        bus=bus,
    )
    escalations = EscalationService(escalations=escalation_records, clock=clock, bus=bus)
    handover = Handover(escalations=escalations, scheduling=scheduling, bus=bus)
    engagement = EngagementService(
        conversations=conversations,
        directory=directory,
        scheduling=scheduling,
        handover=handover,
        texts=texts,
        config=config,
        bus=bus,
    )
    risk = RiskService(scorer=scorer or LocalLogisticScorer.from_file(clock), bus=bus)

    tool_parts = {
        "conversations": conversations,
        "directory": directory,
        "scheduling": scheduling,
        "backfill": backfill,
        "handover": handover,
        "risk": risk,
        "texts": texts,
        "config": config,
        "clock": clock,
        "bus": bus,
    }
    return Core(
        config=config,
        clock=clock,
        log=log,
        bus=bus,
        policy=policy,
        texts=texts,
        slots=slots,
        appointments=appointments,
        waitlist=waitlist,
        offers=offers,
        conversations=conversations,
        escalation_records=escalation_records,
        directory=directory,
        transcript=transcript_for(clock, store),
        scheduling=scheduling,
        backfill=backfill,
        escalations=escalations,
        handover=handover,
        engagement=engagement,
        risk=risk,
        outreach_tools=OutreachTools(**tool_parts),
        backfill_tools=BackfillTools(**tool_parts),
        patient=PatientActions(
            conversations=conversations,
            directory=directory,
            handover=handover,
            texts=texts,
            config=config,
            bus=bus,
        ),
        coordinator=CoordinatorActions(
            escalations=escalations,
            conversations=conversations,
            scheduling=scheduling,
            directory=directory,
            bus=bus,
        ),
        tokens=PatientTokens(clock=clock, ttl=config.token_ttl),
        store=store,
    )
