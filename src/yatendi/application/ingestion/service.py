"""Adding knowledge: store the source, enqueue the work, return at once.

Serving is decoupled from ingesting. A request that uploads a file does not
wait for extraction and embeddings; it gets back a source in `processing`
state, and a worker moves it to `active` (or `error`, with the reason).
"""

from __future__ import annotations

from yatendi.application.ports.sources_repo import NewSource, SourceRepository
from yatendi.domain.identity import Principal, Scope
from yatendi.domain.knowledge import Source, SourceKind

MAX_SOURCE_BYTES = 5 * 1024 * 1024


class SourceTooLarge(ValueError):
    pass


class Ingestion:
    def __init__(self, sources: SourceRepository) -> None:
        self._sources = sources

    async def add_text(self, principal: Principal, title: str, text: str) -> Source:
        raw = text.encode()
        return await self._add(
            principal, NewSource(SourceKind.TEXT, title, None, "text/plain", raw)
        )

    async def add_file(
        self, principal: Principal, filename: str, media_type: str | None, data: bytes
    ) -> Source:
        title = filename.rsplit(".", 1)[0].replace("-", " ").replace("_", " ").strip().capitalize()
        new = NewSource(SourceKind.FILE, title or filename, filename, media_type, data)
        return await self._add(principal, new)

    async def add_website(self, principal: Principal, url: str) -> Source:
        # Nothing is fetched here. The worker fetches, through a fetcher that
        # refuses internal addresses.
        return await self._add(principal, NewSource(SourceKind.WEBSITE, url, url))

    async def index_catalog(self, principal: Principal) -> None:
        principal.require(Scope.KNOWLEDGE_WRITE)
        await self._sources.enqueue_catalog_index(principal)

    async def sources(self, principal: Principal) -> list[Source]:
        principal.require(Scope.KNOWLEDGE_READ)
        return await self._sources.all(principal)

    async def _add(self, principal: Principal, new: NewSource) -> Source:
        principal.require(Scope.KNOWLEDGE_WRITE)
        if new.raw is not None and len(new.raw) > MAX_SOURCE_BYTES:
            raise SourceTooLarge(f"a source may be at most {MAX_SOURCE_BYTES // 1024 // 1024} MB")
        return await self._sources.create(principal, new)
