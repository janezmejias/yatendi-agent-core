"""The Anthropic adapter, against the real SDK and a transport that is not the network.

The SDK builds the request and parses the stream; only the bytes on the wire
are played by the test. What is checked is the translation in both directions
and what each kind of failure becomes. Whether the live API accepts these
requests is what the `live` test at the end is for.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Callable
from typing import Any

import anthropic
import httpx2
import pytest

from yatendi.adapters.outbound.model.anthropic_api import AnthropicModel
from yatendi.application.ports.chat_model import ModelUnavailable, SystemPrompt, ToolSpec, Usage
from yatendi.domain.conversation import Message, Opaque, Text, ToolCall, ToolOutput, user_text

SYSTEM = SystemPrompt(stable="You answer for a wholesale business.", context="Today is Monday.")
ORDER_TOOL = ToolSpec(
    "get_order_status",
    "Where an order is.",
    {"type": "object", "properties": {"order_number": {"type": "string"}}},
)
THINKING = {"type": "thinking", "thinking": "", "signature": "sig-1"}

Handler = Callable[[httpx2.Request], httpx2.Response]


def model_with(handler: Handler, **options: Any) -> AnthropicModel:
    return AnthropicModel(
        api_key="test-key",
        model="claude-opus-5-5",
        max_tokens=1000,
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
        **options,
    )


def sse(*events: dict[str, Any]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def stream_of(
    *blocks: dict[str, Any], stop: str = "end_turn", details: dict[str, Any] | None = None
) -> bytes:
    """The events the API sends for a message made of these content blocks."""
    usage = {"input_tokens": 12, "cache_read_input_tokens": 900, "cache_creation_input_tokens": 40}
    start = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {**usage, "output_tokens": 1},
    }
    events: list[dict[str, Any]] = [{"type": "message_start", "message": start}]
    for index, block in enumerate(blocks):
        if block["type"] == "text":
            opening = {"type": "text", "text": ""}
            half = len(block["text"]) // 2
            deltas = [
                {"type": "text_delta", "text": block["text"][:half]},
                {"type": "text_delta", "text": block["text"][half:]},
            ]
        elif block["type"] == "tool_use":
            opening = {**block, "input": {}}
            written = json.dumps(block["input"])
            deltas = [
                {"type": "input_json_delta", "partial_json": written[:7]},
                {"type": "input_json_delta", "partial_json": written[7:]},
            ]
        else:
            opening = {**block, "signature": ""}
            deltas = [{"type": "signature_delta", "signature": block["signature"]}]
        events.append({"type": "content_block_start", "index": index, "content_block": opening})
        events += [{"type": "content_block_delta", "index": index, "delta": d} for d in deltas]
        events.append({"type": "content_block_stop", "index": index})
    ending = {"stop_reason": stop, "stop_sequence": None, "stop_details": details}
    events.append({"type": "message_delta", "delta": ending, "usage": {"output_tokens": 42}})
    events.append({"type": "message_stop"})
    return sse(*events)


def answering(body: bytes, seen: list[dict[str, Any]] | None = None) -> Handler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    return handler


def failing(status: int, kind: str) -> Handler:
    body = {"type": "error", "error": {"type": kind, "message": "no"}}
    return lambda _: httpx2.Response(status, json=body)


# --- the request ------------------------------------------------------------------


async def test_the_request_is_the_conversation_in_wire_form() -> None:
    seen: list[dict[str, Any]] = []
    model = model_with(answering(stream_of({"type": "text", "text": "It shipped."}), seen))
    conversation = [
        user_text("Where is SO-100012?"),
        Message(
            "assistant",
            (
                Opaque(THINKING),
                Text("Let me check."),
                ToolCall("toolu_1", "get_order_status", {"order_number": "SO-100012"}),
            ),
        ),
        Message("user", (ToolOutput("toolu_1", '{"status":"shipped"}'),)),
    ]
    await model.reply(system=SYSTEM, tools=[ORDER_TOOL], messages=conversation)

    (request,) = seen
    assert request["model"] == "claude-opus-5-5" and request["stream"] is True
    assert request["thinking"] == {"type": "adaptive"}
    assert "output_config" not in request, "effort is the model's default unless it is set"
    assert request["tools"] == [
        {
            "name": "get_order_status",
            "description": "Where an order is.",
            "input_schema": ORDER_TOOL.input_schema,
        }
    ]
    assert request["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Where is SO-100012?"}]},
        {
            "role": "assistant",
            "content": [
                THINKING,
                {"type": "text", "text": "Let me check."},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "get_order_status",
                    "input": {"order_number": "SO-100012"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": '{"status":"shipped"}',
                    "is_error": False,
                }
            ],
        },
    ]


async def test_the_part_every_turn_shares_is_marked_for_the_cache() -> None:
    seen: list[dict[str, Any]] = []
    model = model_with(answering(stream_of({"type": "text", "text": "Hi."}), seen), effort="low")
    await model.reply(system=SYSTEM, tools=[], messages=[user_text("hello")])

    (request,) = seen
    assert request["system"] == [
        {"type": "text", "text": SYSTEM.stable, "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": SYSTEM.context},
    ]
    assert request["cache_control"] == {"type": "ephemeral"}, "the growing conversation"
    assert request["output_config"] == {"effort": "low"}
    assert "tools" not in request


# --- the answer -------------------------------------------------------------------


async def test_a_streamed_answer_becomes_blocks_usage_and_words_as_they_arrive() -> None:
    call = {
        "type": "tool_use",
        "id": "toolu_1",
        "name": "get_order_status",
        "input": {"order_number": "SO-100012"},
    }
    body = stream_of(THINKING, {"type": "text", "text": "Let me check."}, call, stop="tool_use")
    heard: list[str] = []

    async def on_text(piece: str) -> None:
        heard.append(piece)

    reply = await model_with(answering(body)).reply(
        system=SYSTEM, tools=[ORDER_TOOL], messages=[user_text("Where is it?")], on_text=on_text
    )
    assert reply.content == (
        Opaque(THINKING),
        Text("Let me check."),
        ToolCall("toolu_1", "get_order_status", {"order_number": "SO-100012"}),
    )
    assert reply.stop == "tool_use" and reply.model == "claude-opus-5-5"
    assert reply.usage == Usage(
        input_tokens=12, output_tokens=42, cache_read_tokens=900, cache_write_tokens=40
    )
    assert heard == ["Let me", " check."]


async def test_reasoning_goes_back_to_the_model_exactly_as_it_came() -> None:
    seen: list[dict[str, Any]] = []
    call = {"type": "tool_use", "id": "toolu_1", "name": "get_order_status", "input": {}}
    model = model_with(answering(stream_of(THINKING, call, stop="tool_use"), seen))
    asked = user_text("Where is it?")
    first = await model.reply(system=SYSTEM, tools=[ORDER_TOOL], messages=[asked])

    result = Message("user", (ToolOutput("toolu_1", "{}"),))
    conversation = [asked, Message("assistant", first.content), result]
    await model.reply(system=SYSTEM, tools=[ORDER_TOOL], messages=conversation)

    # The block is signed for this conversation. An empty `thinking` field that
    # went missing on the way back would be enough to have it rejected.
    assert seen[1]["messages"][1]["content"][0] == THINKING
    assert seen[1]["messages"][:1] == seen[0]["messages"], "the turn only appends"
    assert seen[1]["system"] == seen[0]["system"] and seen[1]["tools"] == seen[0]["tools"]


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("end_turn", "end"),
        ("stop_sequence", "end"),
        ("max_tokens", "max_tokens"),
        ("model_context_window_exceeded", "max_tokens"),
    ],
)
async def test_stop_reasons_are_translated(reason: str, expected: str) -> None:
    body = stream_of({"type": "text", "text": "So far"}, stop=reason)
    reply = await model_with(answering(body)).reply(
        system=SYSTEM, tools=[], messages=[user_text("go on")]
    )
    assert reply.stop == expected


async def test_a_refusal_is_an_answer_not_an_error(caplog: pytest.LogCaptureFixture) -> None:
    details = {"type": "refusal", "category": "cyber", "explanation": "Declined."}
    body = stream_of(stop="refusal", details=details)
    reply = await model_with(answering(body)).reply(
        system=SYSTEM, tools=[], messages=[user_text("…")]
    )
    assert reply.stop == "refusal" and reply.content == ()
    assert "category=cyber" in caplog.text, "an operator can see why"


async def test_a_stop_reason_this_agent_cannot_continue_from_is_a_failure() -> None:
    body = stream_of({"type": "text", "text": "…"}, stop="pause_turn")
    with pytest.raises(ModelUnavailable, match="pause_turn"):
        await model_with(answering(body)).reply(
            system=SYSTEM, tools=[], messages=[user_text("hello")]
        )


# --- failures ---------------------------------------------------------------------


def refused_connection(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("connection refused", request=request)


def error_mid_stream(_: httpx2.Request) -> httpx2.Response:
    start = json.loads(stream_of().split(b"data: ")[1].split(b"\n")[0])
    overloaded = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
    body = sse(start, overloaded)
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)


def cut_mid_stream(request: httpx2.Request) -> httpx2.Response:
    async def body() -> AsyncIterator[bytes]:
        yield stream_of({"type": "text", "text": "Half of an ans"})[:200]
        raise httpx2.ReadError("connection reset", request=request)

    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body())


@pytest.mark.parametrize(
    "handler",
    [
        pytest.param(failing(529, "overloaded_error"), id="overloaded"),
        pytest.param(failing(429, "rate_limit_error"), id="rate-limited"),
        pytest.param(failing(401, "authentication_error"), id="bad-key"),
        pytest.param(refused_connection, id="no-connection"),
        pytest.param(error_mid_stream, id="error-mid-stream"),
        pytest.param(cut_mid_stream, id="cut-mid-stream"),
    ],
)
async def test_what_a_retry_could_fix_is_reported_as_the_model_being_unavailable(
    handler: Handler,
) -> None:
    with pytest.raises(ModelUnavailable):
        await model_with(handler).reply(system=SYSTEM, tools=[], messages=[user_text("hello")])


async def test_a_request_the_api_calls_malformed_is_a_bug_and_is_not_disguised() -> None:
    model = model_with(failing(400, "invalid_request_error"))
    with pytest.raises(anthropic.BadRequestError):
        await model.reply(system=SYSTEM, tools=[], messages=[user_text("hello")])


# --- the real thing ---------------------------------------------------------------


@pytest.mark.live
async def test_live_a_tool_round_trip() -> None:
    """One question that needs a tool, against the real API. Costs a few cents."""
    model = AnthropicModel(
        api_key=os.environ["ANTHROPIC_API_KEY"],
        model=os.environ.get("ANTHROPIC_MODEL", "claude-opus-5-5"),
        max_tokens=4000,
        effort="low",
    )
    tool = ToolSpec(
        "get_order_status",
        "Look up where one of the customer's orders is, by order number.",
        {
            "type": "object",
            "properties": {"order_number": {"type": "string"}},
            "required": ["order_number"],
        },
    )
    asked = user_text("Where is my order SO-100012?")
    first = await model.reply(system=SYSTEM, tools=[tool], messages=[asked])
    (call,) = [block for block in first.content if isinstance(block, ToolCall)]
    assert first.stop == "tool_use" and call.arguments == {"order_number": "SO-100012"}

    output = ToolOutput(call.id, '{"order_number":"SO-100012","status":"shipped"}')
    heard: list[str] = []

    async def on_text(piece: str) -> None:
        heard.append(piece)

    second = await model.reply(
        system=SYSTEM,
        tools=[tool],
        messages=[asked, Message("assistant", first.content), Message("user", (output,))],
        on_text=on_text,
    )
    answer = "".join(block.text for block in second.content if isinstance(block, Text))
    assert second.stop == "end" and "shipped" in answer.lower()
    assert "".join(heard) == answer
