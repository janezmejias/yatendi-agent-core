from __future__ import annotations

import pytest

from tests.conftest import FixedClock
from yatendi.adapters.outbound.postgres.database import Database
from yatendi.application.tools.registry import ToolRegistry
from yatendi.bootstrap.container import build_registry


@pytest.fixture(scope="session")
def tools(db: Database) -> ToolRegistry:
    return build_registry(db, FixedClock())
