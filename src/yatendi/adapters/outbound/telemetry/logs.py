"""Structured logs: one JSON object per line, and one line per finished turn.

The turn line carries the whole trace: every stage with its duration, the
tokens each model call used and what that cost. With the trace id in every
other log line of the same request, "why was this answer slow, or wrong?" is a
search, not a guess.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime

from yatendi.application.tracing import Trace, current_trace


@dataclass(frozen=True, slots=True)
class Price:
    """US dollars per million tokens."""

    input: float
    output: float
    cache_read: float
    cache_write: float


#: Only models whose price is known get a cost. A wrong number is worse than none.
PRICES: dict[str, Price] = {
    "claude-opus-5-5": Price(input=4.00, output=20.00, cache_read=0.20, cache_write=5.00),
}


def cost_usd(model: object, attributes: Mapping[str, object]) -> float | None:
    price = PRICES.get(str(model))
    if price is None:
        return None

    def tokens(name: str) -> int:
        value = attributes.get(name, 0)
        return value if isinstance(value, int) else 0

    dollars = (
        tokens("input_tokens") * price.input
        + tokens("output_tokens") * price.output
        + tokens("cache_read_tokens") * price.cache_read
        + tokens("cache_write_tokens") * price.cache_write
    ) / 1_000_000
    return round(dollars, 6)


class JsonLogTraces:
    def __init__(self) -> None:
        self._logger = logging.getLogger("yatendi.turn")

    def export(self, trace: Trace, fields: Mapping[str, object]) -> None:
        spans = []
        total = 0.0
        for span in trace.spans:
            entry: dict[str, object] = {
                "name": span.name,
                "ms": span.duration_ms,
                **span.attributes,
            }
            if span.name == "model":
                cost = cost_usd(span.attributes.get("model"), span.attributes)
                if cost is not None:
                    entry["cost_usd"] = cost
                    total += cost
            spans.append(entry)
        record = {**fields, "trace_id": trace.id, "cost_usd": round(total, 6), "spans": spans}
        self._logger.info("turn", extra={"fields": record})


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line: dict[str, object] = {
            "at": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        trace = current_trace()
        if trace is not None:
            line["trace_id"] = trace.id
        line.update(getattr(record, "fields", {}))
        if record.exc_info:
            line["exception"] = self.formatException(record.exc_info)
        return json.dumps(line, default=str)


def configure_logging(level: str) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)
