"""A conversation, in the system's own terms.

The loop, the storage and the tests speak these types. Only the model adapter
knows a provider's wire format, so changing provider does not touch stored
conversations or the turn logic.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class Text:
    text: str


@dataclass(frozen=True, slots=True)
class ToolCall:
    """The model asks for a tool to be run."""

    id: str
    name: str
    arguments: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class ToolOutput:
    """What running it returned, as JSON text."""

    call_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True, slots=True)
class Opaque:
    """A block only the model adapter understands, such as the model's reasoning.

    It belongs to the turn that produced it. While that turn's tool loop runs it
    goes back to the model exactly as it came; it is never read, edited or
    stored. A provider can sign reasoning for the exact conversation it was
    written in, and a stored copy would be invalidated by the first thing that
    legitimately changes afterwards: the date in the prompt, the history
    window, a reworded tool.
    """

    data: Mapping[str, Any]


Block = Text | ToolCall | ToolOutput | Opaque
Role = Literal["user", "assistant"]


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: tuple[Block, ...]

    @property
    def text(self) -> str:
        return "".join(block.text for block in self.content if isinstance(block, Text))

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        return tuple(block for block in self.content if isinstance(block, ToolCall))

    @property
    def tool_outputs(self) -> tuple[ToolOutput, ...]:
        return tuple(block for block in self.content if isinstance(block, ToolOutput))

    def storable(self) -> Message:
        """The message as later turns will see it: without the opaque blocks."""
        return Message(self.role, tuple(b for b in self.content if not isinstance(b, Opaque)))


def user_text(text: str) -> Message:
    return Message("user", (Text(text),))


def assistant_text(text: str) -> Message:
    return Message("assistant", (Text(text),))


# --- storage format -------------------------------------------------------------


def block_to_json(block: Block) -> dict[str, Any]:
    match block:
        case Text(text):
            return {"type": "text", "text": text}
        case ToolCall(id, name, arguments):
            return {"type": "tool_call", "id": id, "name": name, "arguments": dict(arguments)}
        case ToolOutput(call_id, content, is_error):
            return {
                "type": "tool_output",
                "call_id": call_id,
                "content": content,
                "is_error": is_error,
            }
        case Opaque():
            raise ValueError("an opaque block belongs to one turn and is not stored")


def block_from_json(data: Mapping[str, Any]) -> Block:
    match data["type"]:
        case "text":
            return Text(data["text"])
        case "tool_call":
            return ToolCall(data["id"], data["name"], data["arguments"])
        case "tool_output":
            return ToolOutput(data["call_id"], data["content"], data["is_error"])
    raise ValueError(f"unknown block type: {data['type']!r}")
