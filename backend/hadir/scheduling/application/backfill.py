"""Backfill: offering a freed slot to the waitlist.

Triggered by ``SlotFreed`` events, not by the run orchestrator, so it works the
same way for a reschedule, a coordinator's cancellation or anything added later.
Choosing who gets the offer is code, so the order is explainable. An agent only
runs the conversation that follows.
"""

from __future__ import annotations

from collections.abc import Collection

from hadir.config import ClinicConfig
from hadir.scheduling.domain import booking
from hadir.scheduling.domain.appointment import Appointment
from hadir.scheduling.domain.policy import PolicyWarning, SchedulingPolicy
from hadir.scheduling.domain.slot import Slot
from hadir.scheduling.domain.waitlist import Offer, OfferStatus, WaitlistEntry
from hadir.shared.clock import Clock
from hadir.shared.events import SYSTEM, Ctx, Event, EventBus, EventType
from hadir.shared.ids import new_id
from hadir.shared.repository import InMemoryRepository


class BackfillService:
    def __init__(
        self,
        *,
        slots: InMemoryRepository[Slot],
        appointments: InMemoryRepository[Appointment],
        waitlist: InMemoryRepository[WaitlistEntry],
        offers: InMemoryRepository[Offer],
        policy: SchedulingPolicy,
        config: ClinicConfig,
        clock: Clock,
        bus: EventBus,
    ) -> None:
        self._slots = slots
        self._appointments = appointments
        self._waitlist = waitlist
        self._offers = offers
        self._policy = policy
        self._config = config
        self._clock = clock
        self._bus = bus
        bus.subscribe(self._on_slot_freed, EventType.SLOT_FREED)

    # --- reads ---------------------------------------------------------------

    def offer(self, offer_id: str) -> Offer:
        return self._offers.get(offer_id)

    def warnings_for_offer(self, offer_id: str) -> frozenset[PolicyWarning]:
        offer = self.offer(offer_id)
        entry = self._waitlist.get(offer.waitlist_entry_id)
        return self._policy.warnings_for(self._slots.get(offer.slot_id), entry.is_new_patient)

    # --- writes --------------------------------------------------------------

    def offer_slot(self, slot_id: str, run_id: str | None = None) -> Offer | None:
        """Offer a free slot to the best waitlist candidate. One pending offer per slot."""
        slot = self._slots.get(slot_id)
        now = self._clock.now()
        if slot.kept_for_a_visit:
            return None  # kept for the breathing test of whoever takes the visit before it
        if not slot.is_available(now) or slot.start <= now:
            return None
        if self._pending_for(slot_id):
            return None
        # Someone who already has an offer waiting is not sent a second one.
        busy = {offer.waitlist_entry_id for offer in self._pending()}
        free_entries = [entry for entry in self._waitlist.all() if entry.id not in busy]
        candidates = booking.select_backfill_candidates(slot, free_entries, self._policy)
        if not candidates:
            return None

        entry = candidates[0]
        offer = Offer(
            id=new_id("ofr"),
            slot_id=slot.id,
            waitlist_entry_id=entry.id,
            patient_id=entry.patient_id,
            expires_at=now + self._config.offer_ttl,
        )
        slot.hold_for(offer.id, now, self._config.offer_ttl)  # nobody else can take it meanwhile
        entry.offered_slot_ids.add(slot.id)
        self._offers.add(offer)
        warnings = self._policy.warnings_for(slot, entry.is_new_patient)
        self._bus.emit(
            EventType.OFFER_MADE,
            Ctx(SYSTEM.actor, run_id=run_id),
            offer_id=offer.id,
            slot_id=slot.id,
            entry_id=entry.id,
            patient_id=entry.patient_id,
            expires_at=offer.expires_at.isoformat(),
            warnings=sorted(warning.value for warning in warnings),
        )
        return offer

    def accept(
        self, offer_id: str, acknowledged: Collection[PolicyWarning], ctx: Ctx
    ) -> Appointment:
        offer = self.offer(offer_id)
        entry = self._waitlist.get(offer.waitlist_entry_id)
        slot = self._slots.get(offer.slot_id)
        now = self._clock.now()
        appointment = booking.book_from_offer(
            offer, entry, slot, self._policy, acknowledged, now, new_id("apt")
        )
        self._appointments.add(appointment)
        self._pair_with_a_test(appointment, slot, ctx)
        self._bus.emit(
            EventType.OFFER_ACCEPTED,
            ctx,
            offer_id=offer.id,
            slot_id=slot.id,
            entry_id=entry.id,
            appointment_id=appointment.id,
            value=self._config.slot_rules[slot.type].value_aed,
            late_new_patient=appointment.late_new_patient,
        )
        return appointment

    def decline(self, offer_id: str, ctx: Ctx) -> Offer | None:
        """Record a decline and pass the slot to the next candidate, if there is one."""
        offer = self.offer(offer_id)
        offer.decline(self._clock.now())
        self._slots.get(offer.slot_id).release_hold(offer.id)
        self._bus.emit(
            EventType.OFFER_DECLINED,
            ctx,
            offer_id=offer.id,
            slot_id=offer.slot_id,
            entry_id=offer.waitlist_entry_id,
        )
        return self.offer_slot(offer.slot_id, run_id=ctx.run_id)

    def expire_due(self, ctx: Ctx = SYSTEM) -> list[Offer]:
        """Expire unanswered offers and cascade each slot to the next candidate."""
        now = self._clock.now()
        expired = [offer for offer in self._offers.all() if offer.is_due(now)]
        for offer in expired:
            offer.expire()
            self._slots.get(offer.slot_id).release_hold(offer.id)
            self._bus.emit(
                EventType.OFFER_EXPIRED,
                ctx,
                offer_id=offer.id,
                slot_id=offer.slot_id,
                entry_id=offer.waitlist_entry_id,
            )
            self.offer_slot(offer.slot_id, run_id=ctx.run_id)
        return expired

    # --- helpers -------------------------------------------------------------

    def _pair_with_a_test(self, visit: Appointment, visit_slot: Slot, ctx: Ctx) -> None:
        """A new patient who takes a consult from the waitlist gets the breathing test
        in the slot kept for it. If the doctor gave that slot away, the visit is
        marked, so that a person arranges a test."""
        if not booking.needs_a_test(visit):
            return
        now = self._clock.now()
        kept = next(iter(self._slots.where(lambda s: s.follows_slot_id == visit_slot.id)), None)
        if kept is None or not kept.is_available(now):
            visit.test_to_arrange = True
            return
        test = booking.book_paired_test(
            visit, visit_slot, kept, new_id("apt"), now, self._config.hold_ttl
        )
        self._appointments.add(test)
        self._bus.emit(
            EventType.PAIRED_TEST_BOOKED,
            ctx,
            appointment_id=test.id,
            paired_with=visit.id,
            slot_id=kept.id,
        )

    def _on_slot_freed(self, event: Event) -> None:
        self.offer_slot(event.payload["slot_id"], run_id=event.run_id)

    def _pending(self) -> list[Offer]:
        return self._offers.where(lambda offer: offer.status is OfferStatus.PENDING)

    def _pending_for(self, slot_id: str) -> list[Offer]:
        return [offer for offer in self._pending() if offer.slot_id == slot_id]
