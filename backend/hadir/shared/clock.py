"""All time comes from an injected clock.

Holds, offers and quiet hours depend on time. Tests need to control it, and a
live demo must not be blocked by quiet hours, so nothing in the domain reads the
system clock directly.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Protocol

# Dubai has no daylight saving, so a fixed offset is exact.
CLINIC_TZ = timezone(timedelta(hours=4), "GST")


class Clock(Protocol):
    def now(self) -> datetime: ...


class SystemClock:
    """Real wall-clock time in the clinic's time zone."""

    def now(self) -> datetime:
        return datetime.now(CLINIC_TZ)


class AppClock:
    """Starts at a chosen moment and then advances in real time.

    The running app starts this at 14:00 on the day before the clinic day, so a
    demo given in the evening is never inside quiet hours.

    It can be stopped and started again. While it is stopped, ``now`` stays at the
    moment it stopped at, so a hold or a waitlist offer keeps the time it had left.
    It never goes backwards.

    ``ticks`` counts real seconds. Tests pass their own, to move real time by hand.
    """

    def __init__(self, start: datetime, *, ticks: Callable[[], float] = time.monotonic) -> None:
        self._start = start
        self._ticks = ticks
        self._origin = ticks()
        self._stopped_at: datetime | None = None

    def now(self) -> datetime:
        if self._stopped_at is not None:
            return self._stopped_at
        return self._start + timedelta(seconds=self._ticks() - self._origin)

    def stop(self) -> None:
        """Hold the clock at this moment. Stopping a stopped clock changes nothing."""
        if self._stopped_at is None:
            self._stopped_at = self.now()

    def go_on(self) -> None:
        """Let a stopped clock advance again, from the moment it stopped at. The time
        it stood still is not made up for. A clock that is going is left alone."""
        if self._stopped_at is not None:
            self._start, self._origin = self._stopped_at, self._ticks()
            self._stopped_at = None


class FakeClock:
    """A clock tests can move by hand."""

    def __init__(self, start: datetime) -> None:
        self._now = start

    def now(self) -> datetime:
        return self._now

    def advance(self, **delta: float) -> None:
        self._now += timedelta(**delta)

    def set(self, moment: datetime) -> None:
        self._now = moment
