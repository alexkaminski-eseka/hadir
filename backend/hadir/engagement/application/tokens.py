"""Patient chat-link tokens.

A token is the only thing a patient presents. It is random, it expires, it maps
to exactly one conversation, and only its hash is stored, so a leak of the
server's state does not leak working links.
"""

from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timedelta

from hadir.shared.clock import Clock
from hadir.shared.errors import NotPermitted

TOKEN_BYTES = 32  # 256 bits of randomness


class PatientTokens:
    def __init__(self, *, clock: Clock, ttl: timedelta) -> None:
        self._clock = clock
        self._ttl = ttl
        self._by_hash: dict[str, tuple[str, datetime]] = {}

    def issue(self, conversation_id: str) -> str:
        token = secrets.token_urlsafe(TOKEN_BYTES)
        self._by_hash[_digest(token)] = (conversation_id, self._clock.now() + self._ttl)
        return token

    def resolve(self, token: str) -> str:
        """Return the one conversation this token opens, or refuse."""
        entry = self._by_hash.get(_digest(token))
        if entry is None:
            raise NotPermitted("unknown link")
        conversation_id, expires_at = entry
        if self._clock.now() >= expires_at:
            raise NotPermitted("this link has expired")
        return conversation_id

    def revoke_all(self) -> None:
        self._by_hash.clear()


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()
