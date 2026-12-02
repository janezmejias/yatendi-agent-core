from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from yatendi.domain.conversation import Block, Message

Stop = Literal["end", "tool_use", "max_tokens", "refusal"]


class ModelUnavailable(Exception):
    """The model cannot be reached or is not configured."""


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    input_schema: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class SystemPrompt:
    stable: str
    """Identical for every turn of an agent: instructions and standing knowledge.
    Together with the tool definitions this is the prefix worth caching."""
    context: str = ""
    """What changes per caller or per day. Kept after the cached prefix."""


@dataclass(frozen=True, slots=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
        )


@dataclass(frozen=True, slots=True)
class ModelReply:
    content: tuple[Block, ...]
    stop: Stop
    usage: Usage = Usage()
    model: str = ""


class ChatModel(Protocol):
    async def reply(
        self,
        *,
        system: SystemPrompt,
        tools: Sequence[ToolSpec],
        messages: Sequence[Message],
        on_text: Callable[[str], Awaitable[None]] | None = None,
    ) -> ModelReply:
        """One model call. `on_text` receives the text as it is generated."""
        ...
