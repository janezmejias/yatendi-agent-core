from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from yatendi.application.tracing import Trace


class TraceSink(Protocol):
    def export(self, trace: Trace, fields: Mapping[str, object]) -> None:
        """Record a finished trace with a few facts about the request.

        Implementations must not raise. Callers never pass message text or tool
        arguments: a trace says what happened and how long it took, not what
        the customer wrote.
        """
        ...
