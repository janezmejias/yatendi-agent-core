"""The MCP door, driven by the official SDK's client over the real ASGI app.

The client is the judge of the protocol: it negotiates the version, sends the
headers the specification asks for, and checks every structured result against
the output schema the server published for that tool.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx2
import psycopg
import pytest
from fastapi import FastAPI
from mcp import Client, MCPError, types
from mcp.client.streamable_http import streamable_http_client

from tests.conftest import World
from tests.integration.test_account_tools import orderable
from yatendi.adapters.outbound.postgres import api_keys
from yatendi.domain.identity import CUSTOMER_SCOPES, Scope, split_api_key

URL = "http://test/mcp"
Headers = dict[str, str]


def http(app: FastAPI, token: str = "", **headers: str) -> httpx2.AsyncClient:
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), headers=headers)


@asynccontextmanager
async def connected(app: FastAPI, token: str, mode: str = "auto") -> AsyncIterator[Client]:
    async with (
        http(app, token) as requests,
        Client(streamable_http_client(URL, http_client=requests), mode=mode) as client,
    ):
        yield client


def key_id_of(token: str) -> str:
    parts = split_api_key(token)
    assert parts is not None
    return parts[0]


def audited(admin_url: str, token: str) -> list[tuple[str, str, str | None]]:
    """(tool, outcome, account) of every call a key made, read as the owner."""
    with psycopg.connect(admin_url) as conn:
        rows = conn.execute(
            "SELECT tool, outcome, account_id::text FROM audit_log WHERE subject = %s ORDER BY id",
            (key_id_of(token),),
        ).fetchall()
    return [(row[0], row[1], row[2]) for row in rows]


# --- what a key is shown ------------------------------------------------------------


async def test_a_key_is_shown_only_the_tools_its_scopes_allow(
    app: FastAPI, api_key: Callable[..., str]
) -> None:
    async with connected(app, api_key(Scope.CATALOG_READ, account=0)) as client:
        narrow = await client.list_tools()
    async with connected(app, api_key(*CUSTOMER_SCOPES, account=0)) as client:
        wide = await client.list_tools()
        assert client.protocol_version == types.LATEST_PROTOCOL_VERSION == "2026-07-28"

    assert [tool.name for tool in narrow.tools] == ["search_catalog", "check_stock"]
    assert {tool.name for tool in wide.tools} >= {"get_order_status", "place_order"}
    assert narrow.cache_scope == "private", "the list depends on the key"
    hints = {tool.name: tool.annotations for tool in wide.tools}
    assert hints["search_catalog"] and hints["search_catalog"].read_only_hint is True
    assert hints["place_order"] and hints["place_order"].read_only_hint is False


async def test_every_tool_answers_in_the_shape_it_publishes(
    app: FastAPI, api_key: Callable[..., str], world: World
) -> None:
    product, sku, cases = orderable(world)
    buyer = 7  # an account no other test reads the orders of: this one places an order
    order = world.account(buyer).orders[-1]
    calls: dict[str, dict[str, Any]] = {
        "search_catalog": {"query": "paper hot cup", "in_stock_only": True},
        "search_policies": {"query": "damaged goods"},
        "check_stock": {"item": product.item_number},
        "get_order_status": {"order_number": order.order_number},
        "list_orders": {},
        "list_open_invoices": {},
        "quote_shipping": {"item": product.item_number, "cases": cases},
        "place_order": {
            "lines": [{"sku": sku, "cases": cases}],
            "idempotency_key": "mcp-test-order-0001",
        },
    }
    async with connected(app, api_key(*CUSTOMER_SCOPES, account=buyer)) as client:
        listed = await client.list_tools()
        assert {tool.name for tool in listed.tools} == set(calls), "a new tool needs a call here"
        for name, arguments in calls.items():
            # The client raises if the result does not match the tool's output schema.
            result = await client.call_tool(name, arguments)
            assert not result.is_error, (name, result.content)
            (text,) = result.content
            assert isinstance(text, types.TextContent)
            assert json.loads(text.text) == result.structured_content


# --- whose data ---------------------------------------------------------------------


async def test_account_tools_answer_for_the_account_of_the_key_and_no_other(
    app: FastAPI, api_key: Callable[..., str], world: World, admin_url: str
) -> None:
    mine, theirs = world.account(0), world.account(1)
    token = api_key(Scope.ORDERS_READ, account=0)
    async with connected(app, token) as client:
        own = await client.call_tool(
            "get_order_status", {"order_number": mine.orders[-1].order_number}
        )
        other = await client.call_tool(
            "get_order_status", {"order_number": theirs.orders[-1].order_number}
        )
        # There is no argument that names an account, so naming one is bad input.
        named = await client.call_tool("list_orders", {"account_id": str(theirs.id)})
        listed = await client.call_tool("list_orders", {"limit": 20})

    assert not own.is_error
    assert other.is_error and "not_found" in _text(other)
    assert named.is_error and "invalid_input" in _text(named)
    numbers = {order["order_number"] for order in listed.structured_content["orders"]}
    assert numbers and numbers.isdisjoint(order.order_number for order in theirs.orders)
    assert audited(admin_url, token) == [
        ("get_order_status", "ok", str(mine.id)),
        ("get_order_status", "failed", str(mine.id)),
        ("list_orders", "invalid", str(mine.id)),
        ("list_orders", "ok", str(mine.id)),
    ]


async def test_a_key_of_the_business_itself_sees_no_customers_orders(
    app: FastAPI, api_key: Callable[..., str]
) -> None:
    async with connected(app, api_key(Scope.CATALOG_READ, Scope.ORDERS_READ)) as client:
        orders = await client.call_tool("list_orders", {})
        catalog = await client.call_tool("search_catalog", {"query": "paper hot cup"})
    assert orders.structured_content == {"orders": []}
    assert catalog.structured_content["results"]


# --- what goes wrong ----------------------------------------------------------------


async def test_a_tool_the_key_may_not_use_does_not_exist_for_it(
    app: FastAPI, api_key: Callable[..., str], admin_url: str
) -> None:
    token = api_key(Scope.CATALOG_READ, account=0)
    async with connected(app, token) as client:
        with pytest.raises(MCPError) as forbidden:
            await client.call_tool("list_open_invoices", {})
        with pytest.raises(MCPError) as unknown:
            await client.call_tool("drop_everything", {})

    assert forbidden.value.code == unknown.value.code == types.INVALID_PARAMS
    assert forbidden.value.message == "Unknown tool: list_open_invoices"
    assert [(tool, outcome) for tool, outcome, _ in audited(admin_url, token)] == [
        ("list_open_invoices", "denied"),
        ("drop_everything", "denied"),
    ]


async def test_bad_input_comes_back_as_something_the_calling_model_can_fix(
    app: FastAPI, api_key: Callable[..., str]
) -> None:
    async with connected(app, api_key(Scope.CATALOG_READ, account=0)) as client:
        result = await client.call_tool("search_catalog", {"query": "cups", "max_unit_price": -1})
    assert result.is_error and result.structured_content is None
    assert "max_unit_price" in _text(result)


# --- who may call at all ------------------------------------------------------------

LIST_TOOLS = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
JSON = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


async def test_nothing_is_served_without_a_valid_api_key(
    app: FastAPI, api_key: Callable[..., str], session: Callable[..., Headers], admin_url: str
) -> None:
    revoked = api_key(Scope.CATALOG_READ, account=0)
    with psycopg.connect(admin_url) as conn:
        assert api_keys.revoke_key(conn, key_id_of(revoked))
    a_customers_session = session(0)["Authorization"].removeprefix("Bearer ")

    for token in ("", "ak_nope_nope", revoked, a_customers_session):
        async with http(app, token, **JSON) as requests:
            response = await requests.post(URL, json=LIST_TOOLS)
        assert response.status_code == 401, token[:12]
        assert response.headers["www-authenticate"] == "Bearer"
        assert response.json()["error"] == "unauthorized"


async def test_a_browser_origin_is_refused_unless_it_is_allowed(
    app: FastAPI, api_key: Callable[..., str]
) -> None:
    token = api_key(Scope.CATALOG_READ, account=0)
    async with http(app, token, Origin="https://evil.example", **JSON) as requests:
        response = await requests.post(URL, json=LIST_TOOLS)
    assert response.status_code == 403 and response.json()["error"] == "forbidden_origin"


async def test_there_is_nothing_to_get_or_delete(app: FastAPI, api_key: Callable[..., str]) -> None:
    async with http(app, api_key(Scope.CATALOG_READ, account=0)) as requests:
        for method in ("GET", "DELETE"):
            response = await requests.request(method, URL)
            assert response.status_code == 405 and response.headers["allow"] == "POST"


async def test_a_client_of_an_earlier_revision_is_served_without_a_session(
    app: FastAPI, api_key: Callable[..., str]
) -> None:
    token = api_key(Scope.CATALOG_READ, Scope.KNOWLEDGE_READ, account=0)
    async with connected(app, token, mode="legacy") as client:
        assert client.protocol_version < "2026"
        tools = await client.list_tools()
        result = await client.call_tool("search_policies", {"query": "returns"})
    assert [tool.name for tool in tools.tools] == [
        "search_catalog",
        "search_policies",
        "check_stock",
    ]
    assert not result.is_error

    initialize = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    }
    async with http(app, token, **JSON) as requests:
        response = await requests.post(URL, json=initialize)
    assert response.status_code == 200
    assert "mcp-session-id" not in response.headers


def _text(result: types.CallToolResult) -> str:
    (block,) = result.content
    assert isinstance(block, types.TextContent)
    return block.text
