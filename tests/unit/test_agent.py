"""The parts of the agent that need no database: prompt, citations, sessions, the stand-in model."""

from __future__ import annotations

import json
import logging
from datetime import date
from uuid import uuid4

import jwt
import pytest
from pydantic import ValidationError

from tests.conftest import settings_for
from yatendi.adapters.inbound.http.sessions import SessionTokens
from yatendi.adapters.outbound.model.scripted import keyword_policy
from yatendi.adapters.outbound.telemetry.logs import JsonFormatter, JsonLogTraces, cost_usd
from yatendi.application.agent.citations import cited, returned_refs
from yatendi.application.agent.prompt import system_prompt
from yatendi.application.ports.chat_model import ToolSpec
from yatendi.application.ports.conversations import AgentProfile
from yatendi.application.tracing import span, start_trace
from yatendi.domain.conversation import (
    Message,
    Opaque,
    Text,
    ToolCall,
    ToolOutput,
    block_from_json,
    block_to_json,
    user_text,
)
from yatendi.domain.identity import CUSTOMER_SCOPES, ActorKind, Scope
from yatendi.domain.orders import Account
from yatendi.domain.retrieval import Candidate

KEY = "unit-test-signing-key-0123456789abcdef"
ACCOUNT = Account("AC-1", "Test Cafe", "Springfield", "IL", "62701", "Net 30")
AGENT = AgentProfile(business="Example Co.", name="Assistant", instructions="Be brief.")
ALL_TOOLS = [
    ToolSpec(name, "", {})
    for name in (
        "search_catalog",
        "search_policies",
        "get_order_status",
        "list_orders",
        "list_open_invoices",
        "check_stock",
        "quote_shipping",
    )
]


# --- conversation blocks ---------------------------------------------------------


def test_the_blocks_of_a_conversation_survive_storage() -> None:
    blocks = [
        Text("hello"),
        ToolCall("c1", "check_stock", {"item": "#4127"}),
        ToolOutput("c1", '{"ok":true}', is_error=False),
    ]
    assert [block_from_json(json.loads(json.dumps(block_to_json(b)))) for b in blocks] == blocks


def test_a_models_reasoning_is_dropped_before_storage_and_cannot_be_stored() -> None:
    reasoning = Opaque({"type": "thinking", "thinking": "", "signature": "abc"})
    call = ToolCall("c1", "check_stock", {"item": "#4127"})
    assert Message("assistant", (reasoning, call)).storable() == Message("assistant", (call,))
    with pytest.raises(ValueError, match="not stored"):
        block_to_json(reasoning)


# --- citations -------------------------------------------------------------------


def test_cited_refs_are_read_in_order_and_once() -> None:
    text = "Use [item:4127], see [doc:returns#2] and again [item:4127]. Not [a link](x) or [1]."
    assert cited(text) == ["item:4127", "doc:returns#2"]


def test_refs_are_collected_from_tool_results_however_deep() -> None:
    results = Message(
        "user",
        (
            ToolOutput("a", json.dumps({"results": [{"ref": "item:1"}, {"ref": "item:2"}]})),
            ToolOutput("b", json.dumps({"ref": "item:3", "variants": [{"sku": "3-A"}]})),
            ToolOutput("c", "not json at all"),
        ),
    )
    assert returned_refs([user_text("hi"), results]) == {"item:1", "item:2", "item:3"}


# --- the system prompt -----------------------------------------------------------


def test_without_standing_knowledge_the_prompt_says_to_look_it_up() -> None:
    prompt = system_prompt(AGENT, [], ACCOUNT, date(2026, 6, 15))
    assert "look it up in the business's documents" in prompt.stable
    assert "Reference documents" not in prompt.stable
    assert "Example Co." in prompt.stable and "Be brief." in prompt.stable
    # Nothing about the customer or the day is in the cacheable part.
    assert "Test Cafe" not in prompt.stable and "2026" not in prompt.stable
    assert "Test Cafe" in prompt.context and "Monday, 2026-06-15" in prompt.context


def test_standing_knowledge_goes_in_the_prompt_labelled_with_its_ref() -> None:
    document = Candidate(
        0, "doc:returns", 'Returns & "damages"', "30 days.", None, 1.0, frozenset()
    )
    prompt = system_prompt(AGENT, [document], ACCOUNT, date(2026, 6, 15))
    assert '<document ref="doc:returns" title="Returns &amp; &quot;damages&quot;">' in prompt.stable
    assert "30 days." in prompt.stable
    assert "reference documents below" in prompt.stable


# --- session tokens --------------------------------------------------------------


def minted(tokens: SessionTokens, **overrides: object) -> str:
    values: dict[str, object] = {"tenant_id": uuid4(), "agent_id": uuid4(), "account_id": uuid4()}
    return tokens.mint(**{**values, **overrides})  # type: ignore[arg-type]


def test_a_session_token_becomes_a_customer_principal() -> None:
    tokens = SessionTokens(KEY)
    account = uuid4()
    principal = tokens.verify(minted(tokens, account_id=account))
    assert principal is not None
    assert principal.account_id == account and principal.kind is ActorKind.SESSION
    assert principal.scopes == CUSTOMER_SCOPES


def test_a_session_can_be_narrower_than_a_customer_but_never_wider() -> None:
    tokens = SessionTokens(KEY)
    narrow = tokens.verify(minted(tokens, scopes=frozenset({Scope.AGENT_CHAT})))
    assert narrow is not None and narrow.scopes == {Scope.AGENT_CHAT}
    wide = tokens.verify(
        minted(tokens, scopes=frozenset({Scope.AGENT_CHAT, Scope.KNOWLEDGE_WRITE}))
    )
    assert wide is not None and wide.scopes == {Scope.AGENT_CHAT}


def test_tokens_that_do_not_verify_are_refused() -> None:
    tokens = SessionTokens(KEY)
    good = minted(tokens)
    header, _, signature = good.split(".")
    claims = jwt.decode(good, KEY, algorithms=["HS256"], audience="yatendi-chat")
    refused = {
        "expired": minted(tokens, ttl_seconds=-10),
        "signed with another key": minted(SessionTokens("another-signing-key-0123456789abcdef")),
        "payload swapped": ".".join((header, minted(tokens).split(".")[1], signature)),
        "no signature, alg none": jwt.encode(claims, "", algorithm="none"),
        "another audience": jwt.encode({**claims, "aud": "someone-else"}, KEY, algorithm="HS256"),
        "missing claims": jwt.encode({"sub": claims["sub"], "aud": "yatendi-chat"}, KEY, "HS256"),
        "ids that are not ids": jwt.encode({**claims, "tid": "1 OR 1=1"}, KEY, algorithm="HS256"),
        "not a token": "hello",
        "empty": "",
    }
    for name, token in refused.items():
        assert tokens.verify(token) is None, name
    assert tokens.verify(good) is not None


# --- the stand-in model ----------------------------------------------------------


def routed(text: str) -> tuple[str, dict[str, object]]:
    call = keyword_policy(ALL_TOOLS, [user_text(text)]).content[0]
    assert isinstance(call, ToolCall)
    return call.name, dict(call.arguments)


def test_the_stand_in_routes_by_keyword() -> None:
    assert routed("where is so-100012?") == ("get_order_status", {"order_number": "SO-100012"})
    assert routed("which invoices are open?")[0] == "list_open_invoices"
    assert routed("show my orders")[0] == "list_orders"
    assert routed("what is your return policy?")[0] == "search_policies"
    assert routed("lids for a 12 oz cup") == ("search_catalog", {"query": "lids for a 12 oz cup"})
    assert routed("Is item #4127 in stock?") == ("check_stock", {"item": "4127"})
    quote = ("quote_shipping", {"item": "4127", "units": 2000})
    assert routed("What does it cost to ship 2,000 units of #4127?") == quote
    assert routed("shipping for 12 cases of item 4127")[1] == {"item": "4127", "cases": 12}


def test_the_stand_in_puts_numbers_in_filters_like_the_real_model_is_asked_to() -> None:
    _, arguments = routed("hot cups under 20 cents that are in stock")
    assert arguments["max_unit_price"] == "0.2" and arguments["in_stock_only"] is True
    assert routed("bags below $0.35")[1]["max_unit_price"] == "0.35"


def test_the_stand_in_does_not_call_a_tool_it_was_not_offered() -> None:
    reply = keyword_policy(ALL_TOOLS[:1], [user_text("which invoices are open?")])
    assert reply.stop == "end" and not [b for b in reply.content if isinstance(b, ToolCall)]


# --- telemetry -------------------------------------------------------------------


def test_cost_is_computed_for_a_known_model_and_left_out_for_an_unknown_one() -> None:
    usage = {"input_tokens": 1000, "output_tokens": 500, "cache_read_tokens": 10_000}
    assert cost_usd("claude-opus-5-5", usage) == pytest.approx(0.004 + 0.010 + 0.002)
    assert cost_usd("some-future-model", usage) is None


def test_a_turn_is_logged_as_one_json_line_with_its_spans(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with start_trace() as trace:
        with span("model", step=1) as attrs:
            attrs.update(model="claude-opus-5-5", input_tokens=1000, output_tokens=100)
        with span("tool:check_stock") as attrs:
            attrs["outcome"] = "ok"
        with caplog.at_level(logging.INFO, logger="yatendi.turn"):
            JsonLogTraces().export(trace, {"outcome": "end", "tenant": "t"})
        line = json.loads(JsonFormatter().format(caplog.records[-1]))

    assert line["trace_id"] == trace.id and line["outcome"] == "end"
    assert [s["name"] for s in line["spans"]] == ["model", "tool:check_stock"]
    assert line["spans"][0]["cost_usd"] == line["cost_usd"] == pytest.approx(0.006)


# --- settings --------------------------------------------------------------------


def test_settings_refuse_combinations_that_cannot_work() -> None:
    with pytest.raises(ValidationError, match="ANTHROPIC_API_KEY"):
        settings_for("postgresql://x", chat_model="anthropic")
    with pytest.raises(ValidationError, match="shorter than"):
        settings_for("postgresql://x", turn_deadline_seconds=90, turn_lease_seconds=90)
    with pytest.raises(ValidationError):
        settings_for("postgresql://x", session_signing_key="too-short")
    assert settings_for("postgresql://x", anthropic_api_key="").anthropic_api_key is None
