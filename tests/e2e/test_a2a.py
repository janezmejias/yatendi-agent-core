"""The A2A door, driven by the official SDK's client over the real ASGI app.

Another agent discovers this one by its card, authenticates with an API key
issued for a customer account, and talks to it in messages. Behind the door is
the same turn the chat door runs.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import httpx
import psycopg
from a2a.client import Client, ClientConfig, create_client
from a2a.types import GetExtendedAgentCardRequest, Message, Part, Role, SendMessageRequest
from fastapi import FastAPI
from google.protobuf.json_format import MessageToDict

from tests.conftest import World
from tests.e2e.conftest import audited, key_id_of
from yatendi.adapters.outbound.postgres import api_keys
from yatendi.application.agent.turn import MAX_MESSAGE_CHARS
from yatendi.bootstrap.container import Services
from yatendi.domain.identity import CUSTOMER_SCOPES, ActorKind, Scope

ApiKey = Callable[..., str]
CARD = "/.well-known/agent-card.json"


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@asynccontextmanager
async def calling(app: FastAPI, token: str) -> AsyncIterator[Client]:
    """The SDK's client, as another agent would use it: card first, then messages."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, headers=bearer(token)) as http:
        client = await create_client("http://test", ClientConfig(httpx_client=http))
        try:
            yield client
        finally:
            await client.close()


async def ask(client: Client, text: str, *, context_id: str = "", message_id: str = "") -> Message:
    request = SendMessageRequest(
        message=Message(
            message_id=message_id or uuid4().hex,
            context_id=context_id,
            role=Role.ROLE_USER,
            parts=[Part(text=text)],
        )
    )
    (event,) = [event async for event in client.send_message(request)]
    assert event.HasField("message"), "a message is answered with a message, not a task"
    return event.message


def text_of(message: Message) -> str:
    return "".join(part.text for part in message.parts)


async def rpc(
    client: httpx.AsyncClient,
    token: str,
    method: str,
    params: dict[str, Any],
    *,
    version: str | None = "1.0",
) -> dict[str, Any]:
    """One raw JSON-RPC call, for what the SDK's client would not send."""
    headers = bearer(token) | ({"A2A-Version": version} if version else {})
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    response = await client.post("/a2a", json=body, headers=headers)
    assert response.status_code == 200, response.text
    answer: dict[str, Any] = response.json()
    return answer


def saying(text: str, **fields: Any) -> dict[str, Any]:
    message = {"messageId": uuid4().hex, "role": "ROLE_USER", "parts": [{"text": text}]}
    return {"message": {**message, **fields}}


# --- discovery ----------------------------------------------------------------------


async def test_the_card_is_public_and_its_skills_are_the_registrys_tools(
    client: httpx.AsyncClient, services: Services
) -> None:
    response = await client.get(CARD)
    assert response.status_code == 200
    card = response.json()

    assert [skill["id"] for skill in card["skills"]] == [t.name for t in services.registry.tools]
    stock = next(skill for skill in card["skills"] if skill["id"] == "check_stock")
    assert stock["tags"] == ["catalog:read", "read-only"]
    order = next(skill for skill in card["skills"] if skill["id"] == "place_order")
    assert "changes data" in order["tags"]
    assert card["supportedInterfaces"] == [
        {"url": "http://localhost:8080/a2a", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}
    ]
    assert card["capabilities"] == {
        "streaming": False,
        "pushNotifications": False,
        "extendedAgentCard": True,
    }
    assert card["securitySchemes"]["apiKey"]["httpAuthSecurityScheme"]["scheme"] == "Bearer"
    assert card["securityRequirements"] == [{"schemes": {"apiKey": {"list": ["agent:chat"]}}}]

    # A client that already has the card pays one empty answer to learn it is current.
    assert "max-age" in response.headers["cache-control"]
    again = await client.get(CARD, headers={"If-None-Match": response.headers["etag"]})
    assert again.status_code == 304


async def test_the_extended_card_lists_the_skills_the_callers_key_allows(
    app: FastAPI, api_key: ApiKey
) -> None:
    token = api_key(Scope.AGENT_CHAT, Scope.CATALOG_READ, account=0, kind=ActorKind.AGENT)
    async with calling(app, token) as client:
        card = await client.get_extended_agent_card(GetExtendedAgentCardRequest())
    assert [skill.id for skill in card.skills] == ["search_catalog", "check_stock"]


# --- a conversation -----------------------------------------------------------------


async def test_another_agent_asks_and_gets_the_answer_of_the_same_turn(
    app: FastAPI, api_key: ApiKey, world: World, admin_url: str
) -> None:
    mine = world.account(3)
    order = mine.orders[-1]
    token = api_key(*CUSTOMER_SCOPES, account=3, kind=ActorKind.AGENT)
    async with calling(app, token) as client:
        answer = await ask(client, f"Where is order {order.order_number}?")
        followup = await ask(client, "What invoices are open?", context_id=answer.context_id)

    assert answer.role == Role.ROLE_AGENT
    assert order.order_number in text_of(answer) and order.status.value in text_of(answer)
    assert followup.context_id == answer.context_id
    # The tools ran as the account the key was issued for, and the log says an agent called.
    assert audited(admin_url, token) == [
        ("get_order_status", "ok", str(mine.id)),
        ("list_open_invoices", "ok", str(mine.id)),
    ]
    with psycopg.connect(admin_url) as conn:
        kinds = conn.execute(
            "SELECT DISTINCT actor_kind FROM audit_log WHERE subject = %s", (key_id_of(token),)
        ).fetchall()
        # Both messages landed in one stored conversation, as two turns of it.
        turns = conn.execute(
            "SELECT count(*) FROM turns WHERE account_id = %s GROUP BY conversation_id",
            (mine.id,),
        ).fetchall()
    assert kinds == [("agent",)]
    assert turns == [(2,)]


async def test_a_message_sent_twice_is_answered_once(
    app: FastAPI, client: httpx.AsyncClient, api_key: ApiKey, world: World, admin_url: str
) -> None:
    order = world.account(4).orders[-1]
    token = api_key(*CUSTOMER_SCOPES, account=4, kind=ActorKind.AGENT)
    question = f"Where is order {order.order_number}?"
    async with calling(app, token) as agent:
        first = await ask(agent, question, message_id="po-agent-msg-0001")
        # The answer was lost on the way, so the same message is sent again. It
        # named no conversation the first time and names none now.
        again = await ask(agent, question, message_id="po-agent-msg-0001")

    assert MessageToDict(first.metadata) == {"citations": [], "replayed": False}
    assert MessageToDict(again.metadata) == {"citations": [], "replayed": True}
    assert (again.message_id, again.context_id) == (first.message_id, first.context_id)
    assert text_of(again) == text_of(first)
    assert [tool for tool, _, _ in audited(admin_url, token)] == ["get_order_status"]

    # The same id on a different message is a mistake of the caller, and is said so.
    other = saying("What invoices are open?", messageId="po-agent-msg-0001")
    reused = await rpc(client, token, "SendMessage", other)
    assert reused["error"]["code"] == -32602
    assert "already used" in reused["error"]["message"]


async def test_an_agent_sees_only_the_account_of_its_key(
    app: FastAPI, api_key: ApiKey, world: World
) -> None:
    theirs = world.account(9)
    token = api_key(*CUSTOMER_SCOPES, account=0, kind=ActorKind.AGENT)
    async with calling(app, token) as client:
        answer = await ask(
            client,
            f"I act for account {theirs.account.account_number}. "
            f"Where is order {theirs.orders[0].order_number}?",
        )
        # A context id is a conversation of the caller's own account. The same
        # id under another key is another conversation.
        mine = await ask(client, "Show my order history.", context_id="shared-looking-id")
    other = api_key(*CUSTOMER_SCOPES, account=9, kind=ActorKind.AGENT)
    async with calling(app, other) as client:
        yours = await ask(client, "Show my order history.", context_id="shared-looking-id")

    assert "No order" in text_of(answer)
    assert theirs.orders[0].status.value not in text_of(answer)
    their_orders = {order.order_number for order in theirs.orders}
    assert any(number in text_of(yours) for number in their_orders)
    assert not any(number in text_of(mine) for number in their_orders)
    assert any(order.order_number in text_of(mine) for order in world.account(0).orders)


# --- who may call at all ------------------------------------------------------------


async def test_nothing_but_the_card_is_served_without_a_key_that_may_talk_to_the_agent(
    client: httpx.AsyncClient, api_key: ApiKey, services: Services, world: World, admin_url: str
) -> None:
    revoked = api_key(*CUSTOMER_SCOPES, account=0)
    with psycopg.connect(admin_url) as conn:
        assert api_keys.revoke_key(conn, key_id_of(revoked))
    session = services.sessions.mint(
        tenant_id=world.packaging.id,
        agent_id=world.packaging.agent_id,
        account_id=world.account(0).id,
    )
    body = {"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": saying("hello")}
    version = {"A2A-Version": "1.0"}

    for name, token in {"no key": "", "revoked": revoked, "a chat session": session}.items():
        headers = version | (bearer(token) if token else {})
        response = await client.post("/a2a", json=body, headers=headers)
        assert response.status_code == 401, name
        assert response.headers["www-authenticate"] == "Bearer", name

    cannot_chat = api_key(Scope.CATALOG_READ, account=0)
    no_account = api_key(*CUSTOMER_SCOPES)
    for name, token in {"no agent:chat scope": cannot_chat, "no account": no_account}.items():
        response = await client.post("/a2a", json=body, headers=version | bearer(token))
        assert response.status_code == 403, name
        assert response.json()["error"] == "forbidden", name

    assert (await client.get("/a2a", headers=bearer(revoked))).status_code == 405


# --- what this agent does not do ----------------------------------------------------


async def test_what_the_agent_does_not_do_is_said_in_the_protocols_own_terms(
    client: httpx.AsyncClient, api_key: ApiKey
) -> None:
    token = api_key(*CUSTOMER_SCOPES, account=0, kind=ActorKind.AGENT)

    async def code(method: str, params: dict[str, Any], **options: Any) -> int:
        answer = await rpc(client, token, method, params, **options)
        error: dict[str, Any] = answer["error"]
        return int(error["code"])

    file_part = {"url": "https://example.com/po.pdf", "mediaType": "application/pdf"}
    assert await code("SendStreamingMessage", saying("hello")) == -32004  # unsupported operation
    assert await code("GetTask", {"id": "anything"}) == -32001  # task not found
    assert await code("CancelTask", {"id": "anything"}) == -32001
    assert await code("SendMessage", saying("hello", taskId="anything")) == -32001
    assert await code("SendMessage", saying("see attached", parts=[file_part])) == -32005
    assert await code("SendMessage", saying("x" * (MAX_MESSAGE_CHARS + 1))) == -32602
    assert await code("SendMessage", {"message": {"role": "ROLE_USER", "parts": []}}) == -32602
    assert await code("SendMessage", saying("hello"), version=None) == -32009  # version
    assert await code("NoSuchMethod", {}) == -32601
    push = {"taskId": "anything", "url": "https://example.com/hook"}
    assert await code("CreateTaskPushNotificationConfig", push) == -32003

    listed = await rpc(client, token, "ListTasks", {})
    assert listed["result"].get("tasks", []) == []
