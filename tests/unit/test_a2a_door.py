"""What the A2A door tells its caller when the turn behind it fails.

The SDK answers an exception it does not know with the exception's own text,
so every failure of a turn has to leave the door as one this module chose.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from starlette.applications import Starlette
from starlette.routing import Route

from tests.conftest import Budget, MemoryAudit
from yatendi.adapters.inbound.a2a.server import A2A_PATH, A2aDoor
from yatendi.application.agent.turn import MessageRejected
from yatendi.application.ports.chat_model import ModelUnavailable
from yatendi.application.ports.conversations import IdempotencyKeyReused, TurnInProgress
from yatendi.application.tools.registry import ToolRegistry
from yatendi.domain.identity import CUSTOMER_SCOPES, ActorKind, Principal

CALLER = Principal(uuid4(), uuid4(), uuid4(), CUSTOMER_SCOPES, ActorKind.AGENT, "ak_test")


class FailingAgent:
    """Stands in for the agent: every turn fails the same way."""

    def __init__(self, error: Exception) -> None:
        self._error = error

    async def open_conversation(self, principal: Principal, conversation_id: UUID) -> UUID:
        return conversation_id

    async def turn(self, *args: Any, **kwargs: Any) -> Any:
        raise self._error


class AnyKey:
    async def authenticate(self, token: str) -> Principal | None:
        return CALLER


async def answer_when(error: Exception) -> dict[str, Any]:
    registry = ToolRegistry([], audit=MemoryAudit(), limiter=Budget())
    door = A2aDoor(FailingAgent(error), registry, AnyKey(), public_url="http://test")  # type: ignore[arg-type]
    app = Starlette(routes=[Route(A2A_PATH, endpoint=door)])
    message = {"messageId": "m-1", "role": "ROLE_USER", "parts": [{"text": "hello"}]}
    body = {"jsonrpc": "2.0", "id": 7, "method": "SendMessage", "params": {"message": message}}
    headers = {"Authorization": "Bearer anything", "A2A-Version": "1.0"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as http:
        response = await http.post(f"http://test{A2A_PATH}", json=body, headers=headers)
    assert response.status_code == 200
    answer: dict[str, Any] = response.json()
    assert answer["id"] == 7 and "result" not in answer
    return answer


@pytest.mark.parametrize(
    ("error", "code", "says"),
    [
        (MessageRejected("A message must have between 1 and 4000 characters."), -32602, "4000"),
        (IdempotencyKeyReused(), -32602, "already used for a different message"),
        (TurnInProgress(), -32603, "Retry shortly"),
        (ModelUnavailable("OverloadedError"), -32603, "not available right now"),
        (TimeoutError(), -32603, "took too long"),
    ],
)
async def test_a_failed_turn_is_reported_in_words_chosen_for_the_caller(
    error: Exception, code: int, says: str
) -> None:
    answer = await answer_when(error)
    assert answer["error"]["code"] == code
    assert says in answer["error"]["message"]
    assert "OverloadedError" not in str(answer)


async def test_an_unexpected_failure_says_nothing_about_itself() -> None:
    answer = await answer_when(RuntimeError("could not connect: password=hunter2"))
    assert answer["error"]["code"] == -32603
    assert answer["error"]["message"] == "Something went wrong."
    assert "hunter2" not in str(answer)
