"""A slot can be held, booked once, and freed."""

from __future__ import annotations

from datetime import timedelta

import pytest

from hadir.scheduling.domain.slot import SlotState
from hadir.scheduling.domain.slot_types import SlotType
from hadir.shared.errors import HoldExpired, RuleViolation
from tests.builders import CLINIC_DAY, NOW, TTL, at, booked, make_slot


def spirometry():
    return make_slot(SlotType.SPIROMETRY, at(CLINIC_DAY, 9))


def test_a_slot_cannot_be_booked_twice():
    slot = booked(spirometry(), "apt-1")

    with pytest.raises(RuleViolation):
        slot.hold_for("apt-2", NOW, TTL)
    with pytest.raises(RuleViolation):
        slot.book("apt-2", "apt-2", NOW)
    assert slot.appointment_id == "apt-1"


def test_an_expired_hold_cannot_become_a_booking():
    slot = spirometry()
    slot.hold_for("apt-1", NOW, TTL)

    with pytest.raises(HoldExpired):
        slot.book("apt-1", "apt-1", NOW + TTL)

    assert slot.state is SlotState.OPEN
    assert slot.hold is None


def test_only_the_holder_can_book_a_held_slot():
    slot = spirometry()
    slot.hold_for("apt-1", NOW, TTL)

    with pytest.raises(RuleViolation):
        slot.book("apt-2", "apt-2", NOW)
    with pytest.raises(RuleViolation):
        slot.hold_for("apt-2", NOW, TTL)

    slot.book("apt-1", "apt-1", NOW + timedelta(minutes=5))
    assert slot.state is SlotState.BOOKED


def test_a_slot_must_be_held_before_it_is_booked():
    with pytest.raises(RuleViolation):
        spirometry().book("apt-1", "apt-1", NOW)


def test_an_expired_hold_lets_someone_else_take_the_slot():
    slot = spirometry()
    slot.hold_for("apt-1", NOW, TTL)

    later = NOW + TTL + timedelta(seconds=1)
    assert slot.is_available(later)
    slot.hold_for("apt-2", later, TTL)
    assert slot.hold is not None and slot.hold.holder_id == "apt-2"


def test_a_freed_slot_returns_to_freed_when_its_hold_expires():
    slot = booked(spirometry(), "apt-1")
    slot.free()
    assert slot.state is SlotState.FREED

    slot.hold_for("offer-1", NOW, TTL)
    slot.expire_hold_if_due(NOW + TTL)
    assert slot.state is SlotState.FREED


def test_the_same_holder_can_extend_a_hold():
    slot = spirometry()
    slot.hold_for("apt-1", NOW, TTL)
    slot.hold_for("apt-1", NOW + timedelta(minutes=8), TTL)

    slot.book("apt-1", "apt-1", NOW + timedelta(minutes=15))
    assert slot.state is SlotState.BOOKED


def test_only_a_booked_slot_can_be_freed():
    with pytest.raises(RuleViolation):
        spirometry().free()


def test_releasing_someone_elses_hold_is_refused():
    slot = spirometry()
    slot.hold_for("apt-1", NOW, TTL)
    with pytest.raises(RuleViolation):
        slot.release_hold("apt-2")
