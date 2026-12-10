from __future__ import annotations

import pytest

from hadir.shared.clock import FakeClock
from tests.builders import NOW
from tests.world import World, make_world


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock(NOW)


@pytest.fixture
def world() -> World:
    return make_world()
