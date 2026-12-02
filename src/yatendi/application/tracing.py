"""One trace per request, one span per stage.

The trace answers "why was this answer slow, or wrong?" without guessing: every
stage (retrieve, rerank, model call, each tool) records how long it took and
what it decided, including when it had to degrade.

It is carried in a context variable so that a stage does not need the trace
passed to it. Tasks started with `asyncio.gather` inherit the context, so
tools that run in parallel write to the same trace.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field


@dataclass(slots=True)
class Span:
    name: str
    duration_ms: float
    attributes: dict[str, object]


@dataclass(slots=True)
class Trace:
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    spans: list[Span] = field(default_factory=list)

    def total_ms(self, name: str) -> float:
        return round(sum(s.duration_ms for s in self.spans if s.name == name), 2)

    def as_dict(self) -> dict[str, object]:
        return {
            "trace_id": self.id,
            "spans": [
                {"name": s.name, "duration_ms": s.duration_ms, **s.attributes} for s in self.spans
            ],
        }


_current: ContextVar[Trace | None] = ContextVar("yatendi_trace", default=None)


@contextmanager
def start_trace() -> Iterator[Trace]:
    trace = Trace()
    token = _current.set(trace)
    try:
        yield trace
    finally:
        _current.reset(token)


def current_trace() -> Trace | None:
    return _current.get()


@contextmanager
def span(name: str, **attributes: object) -> Iterator[dict[str, object]]:
    """Time one stage.

    Yields the span's attributes so the stage can record what it found out
    while running, for example `attrs["degraded"] = "reranker unavailable"`.
    Outside a trace this only costs a clock read.
    """
    attrs: dict[str, object] = dict(attributes)
    started = time.perf_counter()
    try:
        yield attrs
    finally:
        trace = _current.get()
        if trace is not None:
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            trace.spans.append(Span(name, elapsed, attrs))
