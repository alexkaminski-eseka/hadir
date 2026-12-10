"""Who is offered a freed slot, and what happens when they do not take it."""

from __future__ import annotations

from datetime import time, timedelta

import pytest

from hadir.config import ClinicConfig
from hadir.scheduling.application.backfill import BackfillService
from hadir.scheduling.domain.appointment import AppointmentStatus, BookingOrigin
from hadir.scheduling.domain.booking import select_backfill_candidates
from hadir.scheduling.domain.slot import SlotState
from hadir.scheduling.domain.slot_types import SlotType
from hadir.scheduling.domain.waitlist import OfferStatus
from hadir.shared.errors import OfferNotPending
from hadir.shared.events import Actor, Ctx, EventBus, EventType, InMemoryEventLog, events_of
from hadir.shared.repository import InMemoryRepository
from tests.builders import CLINIC_DAY, POLICY, at, booked, make_entry, make_slot

AGENT = Ctx(Actor.AGENT)


class Setup:
    def __init__(self, clock):
        self.clock = clock
        self.config = ClinicConfig()
        self.log = InMemoryEventLog()
        self.bus = EventBus(self.log, clock)
        self.slots = InMemoryRepository("slot")
        self.appointments = InMemoryRepository("appointment")
        self.waitlist = InMemoryRepository("waitlist entry")
        self.offers = InMemoryRepository("offer")
        self.service = BackfillService(
            slots=self.slots,
            appointments=self.appointments,
            waitlist=self.waitlist,
            offers=self.offers,
            policy=POLICY,
            config=self.config,
            clock=clock,
            bus=self.bus,
        )

    def freed_slot(self, slot_type=SlotType.SPIROMETRY, hour=9, minute=0, day=CLINIC_DAY):
        slot = booked(make_slot(slot_type, at(day, hour, minute)), "apt-old")
        slot.free()
        return self.slots.add(slot)

    def add(self, *entries):
        for entry in entries:
            self.waitlist.add(entry)


@pytest.fixture
def setup(clock):
    return Setup(clock)


# --- choosing the candidate ---------------------------------------------------


def test_candidates_are_ordered_by_priority_then_first_in(setup):
    slot = setup.freed_slot()
    urgent = make_entry("urgent", {SlotType.SPIROMETRY}, priority=1, added_minutes_ago=10)
    early = make_entry("early", {SlotType.SPIROMETRY}, priority=3, added_minutes_ago=500)
    late = make_entry("late", {SlotType.SPIROMETRY}, priority=3, added_minutes_ago=5)

    ordered = select_backfill_candidates(slot, [late, early, urgent], POLICY)

    assert [entry.id for entry in ordered] == ["urgent", "early", "late"]


def test_only_people_who_can_take_the_slot_are_candidates(setup):
    slot = setup.freed_slot(hour=9)
    wrong_type = make_entry("wrong-type", {SlotType.FOLLOW_UP})
    afternoons_only = make_entry("afternoons", {SlotType.SPIROMETRY}, earliest=time(13, 0))
    other_day = make_entry("other-day", {SlotType.SPIROMETRY}, day=CLINIC_DAY + timedelta(days=3))
    inactive = make_entry("inactive", {SlotType.SPIROMETRY})
    inactive.active = False
    fits = make_entry("fits", {SlotType.SPIROMETRY})

    ordered = select_backfill_candidates(
        slot, [wrong_type, afternoons_only, other_day, inactive, fits], POLICY
    )

    assert [entry.id for entry in ordered] == ["fits"]


def test_a_late_slot_goes_to_a_new_patient_only_when_nobody_else_can_take_it(setup):
    late_slot = setup.freed_slot(SlotType.NEW_CONSULT, hour=15, minute=30)
    new_patient = make_entry("new", {SlotType.NEW_CONSULT}, priority=1, is_new_patient=True)
    returning = make_entry("returning", {SlotType.NEW_CONSULT}, priority=5, is_new_patient=False)

    # The returning patient is less urgent but goes first: the slot carries no warning for them.
    ordered = select_backfill_candidates(late_slot, [new_patient, returning], POLICY)
    assert [entry.id for entry in ordered] == ["returning", "new"]

    # With nobody else, the new patient is offered it (with the warning).
    assert select_backfill_candidates(late_slot, [new_patient], POLICY) == [new_patient]


# --- offers -------------------------------------------------------------------


def test_a_freed_slot_is_offered_and_held_for_the_candidate(setup):
    slot = setup.freed_slot()
    setup.add(make_entry("a", {SlotType.SPIROMETRY}))

    offer = setup.service.offer_slot(slot.id)

    assert offer is not None and offer.status is OfferStatus.PENDING
    assert slot.state is SlotState.HELD and slot.hold.holder_id == offer.id
    made = events_of(setup.log, EventType.OFFER_MADE)
    assert len(made) == 1 and made[0].payload["offer_id"] == offer.id


def test_there_is_only_one_pending_offer_per_slot(setup):
    slot = setup.freed_slot()
    setup.add(make_entry("a", {SlotType.SPIROMETRY}), make_entry("b", {SlotType.SPIROMETRY}))

    first = setup.service.offer_slot(slot.id)
    second = setup.service.offer_slot(slot.id)

    assert first is not None and second is None
    assert len(setup.offers.all()) == 1


def test_a_lapsed_hold_does_not_let_a_second_offer_through(setup, clock):
    """The hold and the offer share a time limit. If the hold lapses before anything has
    expired the offer, the slot looks free again, but the first offer is still pending."""
    slot = setup.freed_slot()
    setup.add(make_entry("a", {SlotType.SPIROMETRY}), make_entry("b", {SlotType.SPIROMETRY}))
    setup.service.offer_slot(slot.id)

    clock.advance(minutes=25)

    assert setup.service.offer_slot(slot.id) is None
    pending = [o for o in setup.offers.all() if o.status is OfferStatus.PENDING]
    assert len(pending) == 1


def test_a_slot_freed_event_triggers_an_offer(setup):
    slot = setup.freed_slot()
    setup.add(make_entry("a", {SlotType.SPIROMETRY}))

    setup.bus.emit(EventType.SLOT_FREED, AGENT, slot_id=slot.id, type=slot.type.value, value=800)

    assert len(events_of(setup.log, EventType.OFFER_MADE)) == 1


def test_no_candidate_means_no_offer_and_the_slot_stays_free(setup):
    slot = setup.freed_slot()
    assert setup.service.offer_slot(slot.id) is None
    assert slot.state is SlotState.FREED


def test_accepting_books_the_slot_and_takes_the_person_off_the_waitlist(setup):
    slot = setup.freed_slot()
    entry = make_entry("a", {SlotType.SPIROMETRY})
    setup.add(entry)
    offer = setup.service.offer_slot(slot.id)

    appointment = setup.service.accept(offer.id, acknowledged=(), ctx=AGENT)

    assert slot.state is SlotState.BOOKED and slot.appointment_id == appointment.id
    assert appointment.origin is BookingOrigin.BACKFILL
    assert appointment.status is AppointmentStatus.CONFIRMED
    assert entry.active is False
    assert offer.status is OfferStatus.ACCEPTED


def test_a_decline_cascades_to_the_next_candidate(setup):
    slot = setup.freed_slot()
    first = make_entry("first", {SlotType.SPIROMETRY}, priority=1)
    second = make_entry("second", {SlotType.SPIROMETRY}, priority=2)
    setup.add(first, second)
    offer = setup.service.offer_slot(slot.id)
    assert offer.waitlist_entry_id == "first"

    next_offer = setup.service.decline(offer.id, AGENT)

    assert offer.status is OfferStatus.DECLINED
    assert next_offer is not None and next_offer.waitlist_entry_id == "second"
    assert slot.hold.holder_id == next_offer.id


def test_an_unanswered_offer_expires_and_cascades(setup, clock):
    slot = setup.freed_slot()
    setup.add(
        make_entry("first", {SlotType.SPIROMETRY}, priority=1),
        make_entry("second", {SlotType.SPIROMETRY}, priority=2),
    )
    offer = setup.service.offer_slot(slot.id)

    clock.advance(minutes=19)
    assert setup.service.expire_due() == []

    clock.advance(minutes=2)
    expired = setup.service.expire_due()

    assert [o.id for o in expired] == [offer.id]
    assert offer.status is OfferStatus.EXPIRED
    pending = [o for o in setup.offers.all() if o.status is OfferStatus.PENDING]
    assert [o.waitlist_entry_id for o in pending] == ["second"]
    assert len(events_of(setup.log, EventType.OFFER_EXPIRED)) == 1


def test_an_expired_offer_cannot_be_accepted(setup, clock):
    slot = setup.freed_slot()
    setup.add(make_entry("a", {SlotType.SPIROMETRY}))
    offer = setup.service.offer_slot(slot.id)
    clock.advance(minutes=21)

    with pytest.raises(OfferNotPending):
        setup.service.accept(offer.id, acknowledged=(), ctx=AGENT)

    assert slot.state is not SlotState.BOOKED


def test_nobody_is_offered_the_same_slot_twice(setup):
    slot = setup.freed_slot()
    setup.add(make_entry("only", {SlotType.SPIROMETRY}))
    offer = setup.service.offer_slot(slot.id)

    assert setup.service.decline(offer.id, AGENT) is None
    assert slot.state is SlotState.FREED


def test_a_slot_in_the_past_is_not_offered(setup, clock):
    slot = setup.freed_slot()
    setup.add(make_entry("a", {SlotType.SPIROMETRY}))
    clock.set(slot.start + timedelta(minutes=1))

    assert setup.service.offer_slot(slot.id) is None
