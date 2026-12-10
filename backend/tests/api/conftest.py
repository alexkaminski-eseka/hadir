from __future__ import annotations

import pytest

from tests.api.helpers import Api
from tests.world import World


@pytest.fixture
def api(world: World) -> Api:
    return Api(world)
