from __future__ import annotations

import asyncio

import pytest

from hadir.agents.stub import StubAgent
from hadir.evals.day import DayPlayed, play_day
from tests.builders import CLINIC_DAY
from tests.world import make_world


def clinic():
    world = make_world()
    return world.core, world.data, CLINIC_DAY


@pytest.fixture(scope="module")
def day() -> DayPlayed:
    """One simulated day with the keyword stub and scripted patients. No model anywhere."""
    return asyncio.run(play_day(StubAgent(), clinic))
