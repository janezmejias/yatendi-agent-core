"""Helpers for tests that play the part of the model."""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable, Sequence
from typing import Any

from yatendi.adapters.outbound.model.scripted import Policy
from yatendi.application.ports.chat_model import ModelReply, ToolSpec
from yatendi.domain.conversation import Message

Step = ModelReply | Callable[[Sequence[Message]], ModelReply]


def script(*steps: Step) -> Policy:
    """A model that gives these replies in order, one per call.

    A step can be a function of the conversation so far, for answers that have
    to be built from what a tool returned.
    """
    remaining = iter(steps)

    def policy(_: Sequence[ToolSpec], messages: Sequence[Message]) -> ModelReply:
        step = next(remaining)
        return step(messages) if callable(step) else step

    return policy


def last_output(messages: Sequence[Message]) -> dict[str, Any]:
    """The JSON of the most recent tool result."""
    parsed: dict[str, Any] = json.loads(messages[-1].tool_outputs[-1].content)
    return parsed


def assert_well_formed(messages: Sequence[Message]) -> None:
    """A history any model API accepts: turns alternate, and every call has its result."""
    assert messages[0].role == "user" and messages[0].text
    for before, after in itertools.pairwise(messages):
        assert before.role != after.role
        calls = [call.id for call in before.tool_calls]
        assert [output.call_id for output in after.tool_outputs] == calls
    assert not messages[-1].tool_calls
