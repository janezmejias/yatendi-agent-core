"""Citations are checked, not trusted.

The model is asked to cite the `ref` of whatever it used. Here the refs it cited
are compared with the refs it was actually given: by a tool, or as the label of
a document in the prompt. A ref it made up is reported as unsupported.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator

from yatendi.domain.conversation import Message

_CITATION = re.compile(r"\[((?:item|doc):[^\]\s]{1,120})\]")


def cited(text: str) -> list[str]:
    """The refs cited in `text`, in order, each once."""
    return list(dict.fromkeys(_CITATION.findall(text)))


def returned_refs(messages: Iterable[Message]) -> set[str]:
    """Every `ref` found in the tool results of these messages."""
    refs: set[str] = set()
    for message in messages:
        for output in message.tool_outputs:
            try:
                refs.update(_refs_in(json.loads(output.content)))
            except ValueError:
                continue
    return refs


def _refs_in(payload: object) -> Iterator[str]:
    if isinstance(payload, dict):
        if isinstance(payload.get("ref"), str):
            yield payload["ref"]
        for value in payload.values():
            yield from _refs_in(value)
    elif isinstance(payload, list):
        for value in payload:
            yield from _refs_in(value)
