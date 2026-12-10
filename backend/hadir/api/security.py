"""Coordinator sessions and rate limits.

The coordinator logs in with a key and gets a session cookie. A cookie is used,
not a header, because a browser event stream cannot send custom headers. Only a
hash of the session id is kept on the server.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta

from hadir.shared.clock import Clock

SESSION_COOKIE = "hadir_session"


def keys_match(given: str, expected: str) -> bool:
    """Compare in constant time, so the response time says nothing about the key."""
    return hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class CoordinatorSessions:
    def __init__(self, *, clock: Clock, ttl: timedelta) -> None:
        self._clock = clock
        self._ttl = ttl
        self._expiry_by_hash: dict[str, datetime] = {}

    def open(self) -> str:
        session_id = secrets.token_urlsafe(32)
        self._expiry_by_hash[_digest(session_id)] = self._clock.now() + self._ttl
        return session_id

    def is_valid(self, session_id: str | None) -> bool:
        if not session_id:
            return False
        expires_at = self._expiry_by_hash.get(_digest(session_id))
        return expires_at is not None and self._clock.now() < expires_at

    def close(self, session_id: str | None) -> None:
        if session_id:
            self._expiry_by_hash.pop(_digest(session_id), None)


class RateLimiter:
    """A fixed-window counter per key. Enough for one instance and a demo."""

    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self._windows: dict[str, tuple[datetime, int]] = {}

    def allow(self, key: str, limit: int, window: timedelta = timedelta(minutes=1)) -> bool:
        now = self._clock.now()
        started, count = self._windows.get(key, (now, 0))
        if now - started >= window:
            started, count = now, 0
        self._windows[key] = (started, count + 1)
        return count + 1 <= limit
