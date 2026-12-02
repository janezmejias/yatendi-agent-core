from __future__ import annotations

from collections.abc import Callable

import pytest

from tests.conftest import FixedClock, settings_for
from yatendi.adapters.outbound.postgres.database import Database
from yatendi.application.agent.turn import Agent
from yatendi.application.ports.chat_model import ChatModel
from yatendi.application.tools.registry import ToolRegistry
from yatendi.bootstrap.container import Services, build_services


@pytest.fixture(scope="session")
def tools(services: Services) -> ToolRegistry:
    return services.registry


@pytest.fixture
def agent_with(db: Database, app_url: str, services: Services) -> Callable[..., Agent]:
    """Build the agent around a given model, with the real database behind it."""

    def build(model: ChatModel, **settings: object) -> Agent:
        return build_services(
            settings_for(app_url, **settings), db=db, clock=FixedClock(), model=model
        ).agent

    return build
