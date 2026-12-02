"""The chat model behind the Anthropic Messages API.

The only module that knows Anthropic's wire format. It turns the system's
conversation blocks into a request, streams the answer, and turns the answer
back. It keeps nothing between calls: what the next call needs travels in the
conversation.

Decisions worth knowing about:

* Streamed. A long answer does not sit behind a request timeout, and the
  customer sees the words as they are written.
* The reusable prefix is marked for the prompt cache. Tool definitions and the
  stable half of the system prompt are the same for every turn of an agent and
  are most of the input. The conversation is cached as it grows, so each step
  of a tool loop reads the previous steps from the cache.
* Reasoning stays inside the turn. The model signs its reasoning blocks for the
  exact conversation that produced them. While a turn's tool loop runs they go
  back untouched, which is where the model needs them. The turn does not store
  them (see `Opaque`), so nothing signed is ever replayed against a prompt, a
  tool list or a history that has changed since.
* Tool input is not streamed eagerly. Every input here is a few short fields,
  so letting the API buffer and check the JSON costs nothing. The registry
  validates it against the tool's schema again before anything runs.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal, cast

import anthropic
import httpx2
from anthropic.types import ContentBlock, ContentBlockParam, MessageParam, TextBlockParam, ToolParam
from anthropic.types import Message as ApiMessage

from yatendi.application.ports.chat_model import (
    ModelReply,
    ModelUnavailable,
    Stop,
    SystemPrompt,
    ToolSpec,
    Usage,
)
from yatendi.domain.conversation import Block, Message, Opaque, Text, ToolCall, ToolOutput

logger = logging.getLogger(__name__)

Effort = Literal["low", "medium", "high"]

_STOPS: dict[str, Stop] = {
    "end_turn": "end",
    "stop_sequence": "end",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "model_context_window_exceeded": "max_tokens",
    "refusal": "refusal",
}


class AnthropicModel:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        max_tokens: int,
        effort: Effort | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        # The SDK retries connection errors, 429 and 5xx with backoff, but only
        # until the response starts. A stream that breaks half-way is not retried.
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=max_retries,
            http_client=http_client,
        )
        self._model = model
        self._max_tokens = max_tokens
        self._effort = effort

    async def reply(
        self,
        *,
        system: SystemPrompt,
        tools: Sequence[ToolSpec],
        messages: Sequence[Message],
        on_text: Callable[[str], Awaitable[None]] | None = None,
    ) -> ModelReply:
        try:
            async with self._client.messages.stream(
                model=self._model,
                max_tokens=self._max_tokens,
                system=_system(system),
                tools=[_tool(spec) for spec in tools] if tools else anthropic.omit,
                messages=[_message(message) for message in messages],
                # The model decides how much to think. Effort is the one dial.
                thinking={"type": "adaptive"},
                output_config={"effort": self._effort} if self._effort else anthropic.omit,
                # Caches the conversation so far, wherever it ends in this request.
                cache_control={"type": "ephemeral"},
            ) as stream:
                if on_text is not None:
                    async for text in stream.text_stream:
                        await on_text(text)
                message = await stream.get_final_message()
        except anthropic.BadRequestError:
            raise  # the request itself is wrong: a bug here, not an outage
        except (anthropic.APIError, httpx2.HTTPError) as error:
            # Network, rate limit, overload, a bad key, a stream cut half-way.
            # The turn fails and stores nothing, so the client can retry it.
            logger.warning("model call failed: %s: %s", type(error).__name__, error)
            raise ModelUnavailable(type(error).__name__) from error
        return _reply(message)


# --- request ------------------------------------------------------------------


def _system(prompt: SystemPrompt) -> list[TextBlockParam]:
    # The mark goes at the end of what every turn of this agent shares. Tool
    # definitions come before the system prompt in a request, so it covers both.
    blocks: list[TextBlockParam] = [
        {"type": "text", "text": prompt.stable, "cache_control": {"type": "ephemeral"}}
    ]
    if prompt.context:
        blocks.append({"type": "text", "text": prompt.context})
    return blocks


def _tool(spec: ToolSpec) -> ToolParam:
    return {
        "name": spec.name,
        "description": spec.description,
        "input_schema": dict(spec.input_schema),
    }


def _message(message: Message) -> MessageParam:
    content = [_param(block) for block in message.content]
    if message.role == "user":
        return {"role": "user", "content": content}
    return {"role": "assistant", "content": content}


def _param(block: Block) -> ContentBlockParam:
    match block:
        case Text(text):
            return {"type": "text", "text": text}
        case ToolCall(id, name, arguments):
            return {"type": "tool_use", "id": id, "name": name, "input": dict(arguments)}
        case ToolOutput(call_id, content, is_error):
            return {
                "type": "tool_result",
                "tool_use_id": call_id,
                "content": content,
                "is_error": is_error,
            }
        case Opaque(data):
            return cast("ContentBlockParam", dict(data))


# --- response -----------------------------------------------------------------


def _reply(message: ApiMessage) -> ModelReply:
    stop = _STOPS.get(message.stop_reason or "")
    if stop is None:
        # `pause_turn` belongs to tools the API runs itself; this agent has none.
        raise ModelUnavailable(f"unexpected stop reason {message.stop_reason!r}")
    if stop == "refusal":
        category = message.stop_details.category if message.stop_details else None
        logger.warning("the model refused the request: category=%s", category)
    usage = message.usage
    return ModelReply(
        content=tuple(_block(block) for block in message.content),
        stop=stop,
        usage=Usage(
            input_tokens=usage.input_tokens,  # what was not read from the cache
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_input_tokens or 0,
            cache_write_tokens=usage.cache_creation_input_tokens or 0,
        ),
        model=message.model,
    )


def _block(block: ContentBlock) -> Block:
    if block.type == "text":
        return Text(block.text)
    if block.type == "tool_use":
        return ToolCall(block.id, block.name, block.input)
    # Reasoning, and any block this adapter has no name for: kept as it came.
    return Opaque(block.to_dict(mode="json"))
