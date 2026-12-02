from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

from yatendi.domain.identity import Principal

Outcome = Literal["ok", "denied", "invalid", "failed", "error"]
"""ok: it ran. denied: the caller lacks the scope. invalid: the input was
rejected. failed: an expected "no" (not found, order rejected). error: a
timeout or a bug."""


@dataclass(frozen=True, slots=True)
class AuditEntry:
    tool: str
    arguments: Mapping[str, object]
    outcome: Outcome
    detail: str | None
    duration_ms: int


class AuditLog(Protocol):
    """Append-only record of every tool call: who, what, with which arguments."""

    async def record(self, principal: Principal, entry: AuditEntry) -> None: ...
