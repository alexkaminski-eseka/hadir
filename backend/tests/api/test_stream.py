"""The coordinator's event stream, driven directly so that timing is under the test's control."""

from __future__ import annotations

import asyncio

import pytest

from hadir.api.state import AppState
from hadir.api.stream import HEARTBEAT, RESET, RETRY, event_stream
from hadir.shared.events import SYSTEM, EventType
from tests.api.helpers import Api, new_state
from tests.world import make_world


def test_live_events_arrive_in_log_order_even_when_one_event_triggers_another(api: Api):
    core = api.world.core
    already = len(core.log.all())
    subscribers = core.bus.subscriber_count

    def chain(_) -> None:  # a subscriber that reacts to one event by emitting another
        core.bus.emit(EventType.INSIGHT_PROPOSED, SYSTEM, text="chained")

    core.bus.subscribe(chain, EventType.DAY_LOADED)

    async def scenario() -> list[str]:
        stream = event_stream(lambda: api.state, after=already, heartbeat_seconds=5)
        assert await anext(stream) == RETRY
        waiting = asyncio.ensure_future(anext(stream))
        await asyncio.sleep(0)  # the stream is now waiting for news
        core.bus.emit(EventType.DAY_LOADED, SYSTEM, date="2026-12-09")
        chunks = [await waiting, await anext(stream)]
        assert core.bus.subscriber_count == subscribers + 2  # the chain, and this stream
        await stream.aclose()
        return chunks

    first, second = asyncio.run(scenario())

    assert first.startswith(f"id: {already + 1}\nevent: DayLoaded\n")
    assert second.startswith(f"id: {already + 2}\nevent: InsightProposed\n")
    # Closing the stream (a console going away) removes its subscription.
    assert core.bus.subscriber_count == subscribers + 1 and api.state.stream_wakers == set()


def test_a_quiet_stream_sends_heartbeats(api: Api):
    already = len(api.world.core.log.all())

    async def scenario() -> list[str]:
        stream = event_stream(lambda: api.state, after=already, heartbeat_seconds=0.01)
        chunks = [await anext(stream), await anext(stream), await anext(stream)]
        await stream.aclose()
        return chunks

    assert asyncio.run(scenario()) == [RETRY, HEARTBEAT, HEARTBEAT]


def test_a_reset_tells_an_open_stream_to_start_again_and_ends_it(api: Api):
    holder: dict[str, AppState] = {"state": api.state}
    already = len(api.world.core.log.all())

    async def scenario() -> str:
        stream = event_stream(lambda: holder["state"], after=already, heartbeat_seconds=5)
        await anext(stream)
        waiting = asyncio.ensure_future(anext(stream))
        await asyncio.sleep(0)

        old = holder["state"]
        holder["state"] = new_state(make_world())  # what the reset route does
        for wake in list(old.stream_wakers):
            wake.set()

        chunk = await waiting
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
        return chunk

    assert asyncio.run(scenario()) == RESET
    assert RESET.startswith("id: 0\n")  # so the browser's own reconnect asks for everything


def test_a_position_from_an_earlier_clinic_replays_from_the_start(api: Api):
    total = len(api.world.core.log.all())

    async def scenario() -> list[str]:
        stream = event_stream(lambda: api.state, after=total + 500, limit=1)
        return [chunk async for chunk in stream]

    retry, first = asyncio.run(scenario())

    assert retry == RETRY and first.startswith("id: 1\n")
