"""The coordinator's event stream (server-sent events) and the JSON shapes it shares."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

from hadir.api.state import AppState
from hadir.engagement.domain.transcript import Message
from hadir.shared.events import Event

RETRY = "retry: 2000\n\n"  # how long a browser waits before it reconnects
HEARTBEAT = ": keep-alive\n\n"  # a comment line, so proxies do not close a quiet stream
# Sent when the demo is reset. Its id of 0 makes the browser's reconnect start from the top.
RESET = "id: 0\nevent: reset\ndata: {}\n\n"


def message_view(message: Message) -> dict[str, Any]:
    return {
        "seq": message.seq,
        "role": message.role.value,
        "text": message.text,
        "at": message.at.isoformat(),
    }


def event_view(seq: int, event: Event) -> dict[str, Any]:
    return {
        "seq": seq,
        "type": event.type.value,
        "actor": event.actor.value,
        "at": event.occurred_at.isoformat(),
        "conversation_id": event.conversation_id,
        "run_id": event.run_id,
        "payload": event.payload,
    }


def sse(seq: int, event: Event) -> str:
    return f"id: {seq}\nevent: {event.type.value}\ndata: {json.dumps(event_view(seq, event))}\n\n"


async def event_stream(
    current_state: Callable[[], AppState],
    *,
    after: int = 0,
    limit: int | None = None,
    heartbeat_seconds: float = 15.0,
) -> AsyncIterator[str]:
    """Every event after position ``after``, then new ones as they happen.

    Events are read from the log by position, and the bus is used only as a
    wake-up call. The log is the one place where order is certain: a subscriber
    can emit a second event while the first is still being delivered.

    ``limit`` ends the stream after that many events. The console does not use
    it; tests do.
    """
    app_state = current_state()
    core = app_state.core
    wake = asyncio.Event()

    def on_event(_: Event) -> None:
        wake.set()

    core.bus.subscribe(on_event)
    app_state.stream_wakers.add(wake)
    try:
        yield RETRY
        # A position the log has not reached belongs to an earlier clinic: start again.
        position = after if 0 <= after <= len(core.log.all()) else 0
        sent = 0
        while True:
            wake.clear()
            if current_state() is not app_state:
                yield RESET
                return
            for event in core.log.all()[position:]:
                position += 1
                yield sse(position, event)
                sent += 1
                if limit is not None and sent >= limit:
                    return
            try:
                await asyncio.wait_for(wake.wait(), heartbeat_seconds)
            except TimeoutError:
                yield HEARTBEAT
    finally:
        core.bus.unsubscribe(on_event)
        app_state.stream_wakers.discard(wake)
