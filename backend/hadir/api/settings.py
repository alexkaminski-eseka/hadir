"""API settings, read from the environment. There is no default coordinator key."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlsplit

MIN_KEY_CHARS = 16
MIN_JOIN_CODE_CHARS = 8


@dataclass(frozen=True)
class Settings:
    coordinator_key: str
    allowed_origin: str = "http://localhost:5173"
    cookie_secure: bool = True  # switch off only for plain-http local development
    session_ttl: timedelta = timedelta(hours=12)

    demo_join_code: str | None = None  # live join is off unless a code is set
    demo_max_joins: int = 3
    # The address a phone reaches the app at, for the QR code. Unset: the address the
    # coordinator's own browser is using.
    app_base_url: str | None = None

    max_message_chars: int = 1000
    max_body_bytes: int = 16_384
    messages_per_minute: int = 20
    identity_attempts_per_minute: int = 10  # per address, on top of the per-conversation lockout
    logins_per_minute: int = 5
    joins_per_minute: int = 10

    stream_heartbeat_seconds: float = 15.0
    housekeeping_seconds: float | None = 5.0  # how often offers and holds are checked for expiry
    static_dir: Path | None = None  # the built frontend, served from the same origin

    def __post_init__(self) -> None:
        if len(self.coordinator_key) < MIN_KEY_CHARS:
            raise ValueError(
                f"COORDINATOR_KEY must be set and at least {MIN_KEY_CHARS} characters long"
            )
        if self.demo_join_code is not None and len(self.demo_join_code) < MIN_JOIN_CODE_CHARS:
            raise ValueError(
                f"DEMO_JOIN_CODE must be at least {MIN_JOIN_CODE_CHARS} characters long"
            )
        if self.app_base_url is not None:
            address = urlsplit(self.app_base_url)
            plain = address.scheme in ("http", "https") and address.netloc
            if not plain or address.query or address.fragment:
                raise ValueError("APP_BASE_URL must be a web address, such as https://example.org")
            object.__setattr__(self, "app_base_url", self.app_base_url.rstrip("/"))

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ
        static_dir = env.get("STATIC_DIR")
        return cls(
            coordinator_key=env.get("COORDINATOR_KEY", ""),
            allowed_origin=env.get("ALLOWED_ORIGIN", "http://localhost:5173"),
            cookie_secure=env.get("COOKIE_SECURE", "true").lower() != "false",
            demo_join_code=env.get("DEMO_JOIN_CODE") or None,
            demo_max_joins=int(env.get("DEMO_MAX_JOINS") or 3),
            app_base_url=env.get("APP_BASE_URL", "").strip() or None,
            static_dir=Path(static_dir) if static_dir else None,
        )
