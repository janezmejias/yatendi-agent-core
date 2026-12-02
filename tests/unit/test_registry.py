"""The registry is the one place a tool call is authorized, validated, timed and audited."""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from tests.conftest import Budget, FixedClock, MemoryAudit
from yatendi.application.ports.audit_log import AuditEntry
from yatendi.application.tools.invoices import invoice_tools
from yatendi.application.tools.orders import order_tools
from yatendi.application.tools.place_order import place_order_tools
from yatendi.application.tools.registry import Tool, ToolFailure, ToolInput, ToolRegistry
from yatendi.application.tools.search import search_tools
from yatendi.application.tools.shipping import shipping_tools
from yatendi.application.tools.stock import stock_tools
from yatendi.domain.identity import ActorKind, Principal, Scope


class EchoInput(ToolInput):
    text: str = Field(max_length=20)


class Echo(BaseModel):
    text: str
    account: str | None


def principal(*scopes: Scope) -> Principal:
    return Principal(uuid4(), uuid4(), uuid4(), frozenset(scopes), ActorKind.SESSION, "test")


def make_tool(name: str, scope: Scope, handler: Any = None, *, mutates: bool = False) -> Tool[Any]:
    async def echo(who: Principal, args: EchoInput) -> Echo:
        return Echo(text=args.text, account=str(who.account_id))

    return Tool(name, "Echo.", EchoInput, Echo, frozenset({scope}), mutates, handler or echo)


def registry(
    *tools: Tool[Any], timeout: float = 1.0, calls: int | None = None
) -> tuple[ToolRegistry, MemoryAudit]:
    audit = MemoryAudit()
    limiter = Budget(calls)
    return ToolRegistry(tools, audit=audit, limiter=limiter, timeout_seconds=timeout), audit


async def test_a_tool_runs_as_the_principal_it_was_called_with() -> None:
    reg, audit = registry(make_tool("echo", Scope.CATALOG_READ))
    who = principal(Scope.CATALOG_READ)
    result = await reg.call(who, "echo", {"text": "hi"})
    assert result.ok
    assert result.content == {"text": "hi", "account": str(who.account_id)}
    assert [entry.outcome for _, entry in audit.entries] == ["ok"]


async def test_tools_outside_the_callers_scopes_are_neither_listed_nor_callable() -> None:
    reg, audit = registry(
        make_tool("read", Scope.ORDERS_READ), make_tool("write", Scope.ORDERS_WRITE, mutates=True)
    )
    who = principal(Scope.ORDERS_READ)
    assert [tool.name for tool in reg.offered_to(who)] == ["read"]

    denied = await reg.call(who, "write", {"text": "x"})
    missing = await reg.call(who, "no_such_tool", {"text": "x"})
    assert not denied.ok
    # The caller cannot tell a tool it may not use from one that does not exist.
    assert denied.content["error"] == missing.content["error"] == "not_available"
    assert [entry.outcome for _, entry in audit.entries] == ["denied", "denied"]


async def test_an_identity_smuggled_into_the_arguments_is_rejected() -> None:
    reg, audit = registry(make_tool("echo", Scope.CATALOG_READ))
    result = await reg.call(
        principal(Scope.CATALOG_READ), "echo", {"text": "hi", "account_id": str(uuid4())}
    )
    assert not result.ok
    assert result.content["error"] == "invalid_input"
    assert "account_id" in result.content["message"]
    assert audit.entries[0][1].outcome == "invalid"


async def test_expected_failures_reach_the_caller_and_bugs_do_not() -> None:
    async def refuses(_: Principal, __: EchoInput) -> Echo:
        raise ToolFailure("not_found", "No such thing.")

    async def crashes(_: Principal, __: EchoInput) -> Echo:
        raise RuntimeError("connection string: postgresql://secret")

    reg, audit = registry(
        make_tool("refuses", Scope.CATALOG_READ, refuses),
        make_tool("crashes", Scope.CATALOG_READ, crashes),
    )
    who = principal(Scope.CATALOG_READ)
    refused = await reg.call(who, "refuses", {"text": "x"})
    crashed = await reg.call(who, "crashes", {"text": "x"})
    assert refused.content == {"error": "not_found", "message": "No such thing."}
    assert crashed.content["error"] == "internal_error"
    assert "secret" not in crashed.as_json()
    assert [entry.outcome for _, entry in audit.entries] == ["failed", "error"]


async def test_a_slow_tool_is_stopped() -> None:
    async def sleeps(_: Principal, __: EchoInput) -> Echo:
        await asyncio.sleep(5)
        return Echo(text="late", account=None)

    reg, audit = registry(make_tool("slow", Scope.CATALOG_READ, sleeps), timeout=0.05)
    result = await reg.call(principal(Scope.CATALOG_READ), "slow", {"text": "x"})
    assert result.content["error"] == "timeout"
    assert audit.entries[0][1].outcome == "error"


async def test_a_caller_over_its_budget_runs_nothing_and_adds_nothing_to_the_audit_log() -> None:
    ran: list[str] = []

    async def counts(_: Principal, args: EchoInput) -> Echo:
        ran.append(args.text)
        return Echo(text=args.text, account=None)

    reg, audit = registry(make_tool("echo", Scope.CATALOG_READ, counts), calls=2)
    who = principal(Scope.CATALOG_READ)
    results = [await reg.call(who, "echo", {"text": str(n)}) for n in range(4)]

    assert [result.ok for result in results] == [True, True, False, False]
    assert results[-1].content["error"] == "rate_limited"
    assert ran == ["0", "1"]
    assert len(audit.entries) == 2, "a flood cannot grow the log"


async def test_no_audit_record_means_no_answer() -> None:
    class BrokenAudit:
        async def record(self, _: Principal, __: AuditEntry) -> None:
            raise ConnectionError("audit store is down")

    reg = ToolRegistry(
        [make_tool("echo", Scope.CATALOG_READ)], audit=BrokenAudit(), limiter=Budget()
    )
    result = await reg.call(principal(Scope.CATALOG_READ), "echo", {"text": "hi"})
    assert not result.ok
    assert result.content["error"] == "internal_error"


def test_two_tools_cannot_share_a_name() -> None:
    try:
        registry(make_tool("echo", Scope.CATALOG_READ), make_tool("echo", Scope.ORDERS_READ))
    except ValueError as error:
        assert "echo" in str(error)
    else:
        raise AssertionError("duplicate tool names were accepted")


def test_no_real_tool_accepts_an_identity_as_input() -> None:
    """Who is asking comes from the credential. No tool has a field to say otherwise."""
    tools = [
        *search_tools(None, None, None),  # type: ignore[arg-type]
        *stock_tools(None),  # type: ignore[arg-type]
        *order_tools(None),  # type: ignore[arg-type]
        *invoice_tools(None, FixedClock()),  # type: ignore[arg-type]
        *shipping_tools(None, None),  # type: ignore[arg-type]
        *place_order_tools(None, None),  # type: ignore[arg-type]
    ]
    assert len(tools) == 8
    for tool in tools:
        schema = tool.input_schema
        assert schema["additionalProperties"] is False, tool.name
        for field in schema.get("properties", {}):
            assert not any(word in field for word in ("account", "tenant", "customer", "user")), (
                f"{tool.name}.{field}"
            )
