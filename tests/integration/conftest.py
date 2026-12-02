from __future__ import annotations

import pytest

from yatendi.application.tools.registry import ToolRegistry
from yatendi.bootstrap.container import Services


@pytest.fixture(scope="session")
def tools(services: Services) -> ToolRegistry:
    return services.registry
