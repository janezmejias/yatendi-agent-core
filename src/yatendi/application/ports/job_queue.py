from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Literal, Protocol
from uuid import UUID


@dataclass(frozen=True, slots=True)
class Job:
    id: int
    tenant_id: UUID
    agent_id: UUID
    kind: Literal["ingest_source", "index_catalog"]
    source_id: UUID | None
    attempts: int


class JobQueue(Protocol):
    """Work to do later, at least once. Handlers must be safe to run twice."""

    async def claim(self) -> Job | None:
        """Take one job nobody else is working on, or None if there is none."""
        ...

    async def complete(self, job: Job) -> None: ...

    async def fail(self, job: Job, error: str, *, retry_in: timedelta | None) -> None:
        """Record the failure. With `retry_in` the job runs again later; without, it is dead."""
        ...
