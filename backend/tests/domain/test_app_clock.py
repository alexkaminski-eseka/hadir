"""The app's clock: it advances in real time, and it can be stopped and started again.

A paused run stops it, so that a hold and a waitlist offer keep the time they had
left however long the pause lasts.
"""

from __future__ import annotations

from datetime import timedelta

from hadir.scheduling.domain.slot import SlotState
from hadir.scheduling.domain.slot_types import SlotType
from hadir.shared.clock import AppClock
from tests.builders import CLINIC_DAY, NOW, TTL, at, make_slot


class Ticks:
    """Real time, moved by hand: what the clock reads in place of the computer's counter."""

    def __init__(self) -> None:
        self.seconds = 5000.0

    def __call__(self) -> float:
        return self.seconds

    def go_by(self, **delta: float) -> None:
        self.seconds += timedelta(**delta).total_seconds()


def test_the_clock_starts_at_the_chosen_moment_and_advances_in_real_time():
    ticks = Ticks()
    clock = AppClock(NOW, ticks=ticks)
    assert clock.now() == NOW

    ticks.go_by(minutes=7, seconds=30)

    assert clock.now() == NOW + timedelta(minutes=7, seconds=30)


def test_a_stopped_clock_stands_still_however_long_it_is_stopped():
    ticks = Ticks()
    clock = AppClock(NOW, ticks=ticks)
    ticks.go_by(minutes=5)

    clock.stop()
    stopped_at = clock.now()
    ticks.go_by(hours=3)

    assert stopped_at == NOW + timedelta(minutes=5)
    assert clock.now() == stopped_at


def test_a_clock_that_goes_on_continues_from_the_moment_it_stopped_at():
    ticks = Ticks()
    clock = AppClock(NOW, ticks=ticks)
    ticks.go_by(minutes=5)
    clock.stop()
    ticks.go_by(hours=3)

    clock.go_on()
    assert clock.now() == NOW + timedelta(minutes=5)  # the three hours never happened

    ticks.go_by(minutes=2)
    assert clock.now() == NOW + timedelta(minutes=7)


def test_stopping_twice_keeps_the_first_moment_and_going_on_twice_starts_it_once():
    ticks = Ticks()
    clock = AppClock(NOW, ticks=ticks)
    clock.stop()
    ticks.go_by(minutes=10)
    clock.stop()  # already stopped: it must not move to a later moment
    assert clock.now() == NOW

    clock.go_on()
    ticks.go_by(minutes=1)
    clock.go_on()  # already going: it must not start again from an earlier moment
    ticks.go_by(minutes=1)

    assert clock.now() == NOW + timedelta(minutes=2)


def test_going_on_does_nothing_to_a_clock_that_was_never_stopped():
    ticks = Ticks()
    clock = AppClock(NOW, ticks=ticks)
    ticks.go_by(minutes=4)

    clock.go_on()

    assert clock.now() == NOW + timedelta(minutes=4)


def test_the_clock_never_goes_backwards():
    ticks = Ticks()
    clock = AppClock(NOW, ticks=ticks)
    read = [clock.now()]
    for step in (clock.stop, clock.go_on, clock.go_on, clock.stop, clock.stop, clock.go_on):
        ticks.go_by(seconds=90)
        read.append(clock.now())
        step()
        read.append(clock.now())
        ticks.go_by(seconds=90)
        read.append(clock.now())

    assert read == sorted(read)
    assert read[-1] > read[0]


def test_it_can_be_stopped_and_started_as_often_as_needed():
    ticks = Ticks()
    clock = AppClock(NOW, ticks=ticks)
    for _ in range(3):
        ticks.go_by(minutes=1)  # counted
        clock.stop()
        ticks.go_by(minutes=30)  # not counted
        clock.go_on()

    assert clock.now() == NOW + timedelta(minutes=3)


def test_without_another_counter_the_clock_reads_real_time():
    clock = AppClock(NOW)

    first, second = clock.now(), clock.now()

    assert NOW <= first <= second < NOW + timedelta(minutes=1)


def test_a_hold_keeps_the_time_it_had_left_while_the_clock_is_stopped():
    ticks = Ticks()
    clock = AppClock(NOW, ticks=ticks)
    slot = make_slot(SlotType.FOLLOW_UP, at(CLINIC_DAY, 10))
    slot.hold_for("apt-1", clock.now(), TTL)  # ten minutes
    ticks.go_by(minutes=6)

    clock.stop()
    ticks.go_by(hours=2)  # far longer than the hold
    assert slot.expire_hold_if_due(clock.now()) is False

    clock.go_on()
    ticks.go_by(minutes=3, seconds=59)
    assert slot.expire_hold_if_due(clock.now()) is False  # four minutes were left
    ticks.go_by(seconds=1)
    assert slot.expire_hold_if_due(clock.now()) is True
    assert slot.state is SlotState.OPEN
