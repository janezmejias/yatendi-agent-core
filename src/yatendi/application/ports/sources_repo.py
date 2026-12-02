from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from yatendi.domain.identity import Principal
from yatendi.domain.knowledge import Source, SourceKind


@dataclass(frozen=True, slots=True)
class NewSource:
    kind: SourceKind
    title: str
    uri: str | None = None
    media_type: str | None = None
    raw: bytes | None = None


@dataclass(frozen=True, slots=True)
class StoredSource:
    source: Source
    media_type: str | None
    raw: bytes | None
    content: str | None


class SourceRepository(Protocol):
    async def create(self, principal: Principal, new: NewSource) -> Source:
        """Store the source and enqueue its ingestion, in one transaction."""
        ...

    async def enqueue_catalog_index(self, principal: Principal) -> None: ...

    async def get(self, principal: Principal, source_id: UUID) -> StoredSource | None: ...

    async def all(self, principal: Principal) -> list[Source]: ...

    async def mark_active(self, principal: Principal, source_id: UUID, content: str) -> None: ...

    async def mark_error(self, principal: Principal, source_id: UUID, error: str) -> None: ...

    async def active_texts(self, principal: Principal) -> list[tuple[Source, str]]:
        """Every processed source of the principal's agent, with its full text."""
        ...
