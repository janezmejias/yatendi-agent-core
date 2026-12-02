"""The worker: claim a job, do it, mark it done; on failure, retry with backoff.

Every job is safe to run twice. Indexing the catalog compares content hashes
and only embeds what changed; ingesting a source replaces that source's chunks.
So "at least once" delivery, which is what a queue can honestly promise, is
enough.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import timedelta

from yatendi.application.ports.catalog_repo import CatalogRepository
from yatendi.application.ports.content import PageFetcher, TextExtractor
from yatendi.application.ports.embedder import Embedder
from yatendi.application.ports.job_queue import Job, JobQueue
from yatendi.application.ports.search_index import IndexWriter
from yatendi.application.ports.sources_repo import SourceRepository
from yatendi.domain.identity import ActorKind, Principal, Scope
from yatendi.domain.knowledge import SourceKind, chunk_document, product_document

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 4


def retry_delay(attempts: int) -> timedelta:
    """10 s, 40 s, 160 s: long enough for a provider hiccup to pass."""
    return timedelta(seconds=10 * 4 ** (attempts - 1))


class Worker:
    def __init__(
        self,
        *,
        queue: JobQueue,
        sources: SourceRepository,
        catalog: CatalogRepository,
        index: IndexWriter,
        embedder: Embedder,
        extractor: TextExtractor,
        fetcher: PageFetcher,
    ) -> None:
        self._queue = queue
        self._sources = sources
        self._catalog = catalog
        self._index = index
        self._embedder = embedder
        self._extractor = extractor
        self._fetcher = fetcher

    async def run_once(self) -> bool:
        """Process one job. False means the queue had nothing ready."""
        job = await self._queue.claim()
        if job is None:
            return False
        # The worker acts for the tenant that owns the job, and for nobody
        # else: everything below runs under that tenant's row-level security.
        principal = Principal(
            tenant_id=job.tenant_id,
            agent_id=job.agent_id,
            account_id=None,
            scopes=frozenset({Scope.KNOWLEDGE_WRITE, Scope.CATALOG_READ}),
            kind=ActorKind.WORKER,
            subject=f"job:{job.id}",
        )
        try:
            if job.kind == "index_catalog":
                await self._index_catalog(principal)
            else:
                await self._ingest_source(principal, job)
        except Exception as exc:
            final = job.attempts >= MAX_ATTEMPTS
            logger.exception("job %s failed (attempt %s)", job.id, job.attempts)
            await self._queue.fail(
                job, str(exc), retry_in=None if final else retry_delay(job.attempts)
            )
            if final and job.source_id is not None:
                await self._sources.mark_error(principal, job.source_id, str(exc))
        else:
            await self._queue.complete(job)
        return True

    async def run_until_idle(self) -> int:
        done = 0
        while await self.run_once():
            done += 1
        return done

    async def run_forever(self, poll_seconds: float = 1.0) -> None:
        while True:
            if not await self.run_once():
                await asyncio.sleep(poll_seconds)

    async def _index_catalog(self, principal: Principal) -> None:
        products = await self._catalog.all(principal)
        indexed = await self._index.product_hashes(principal, self._embedder.model)
        documents = {product.id: product_document(product) for product in products}
        changed = {
            product_id: document
            for product_id, document in documents.items()
            if indexed.get(product_id) != document.content_hash
        }
        vectors = await self._embedder.embed_documents(
            [document.text_to_embed for document in changed.values()]
        )
        await self._index.put_products(
            principal,
            self._embedder.model,
            dict(zip(changed, zip(changed.values(), vectors, strict=True), strict=True)),
            keep=list(documents),
        )
        logger.info("catalog indexed: %s products, %s embedded", len(documents), len(changed))

    async def _ingest_source(self, principal: Principal, job: Job) -> None:
        if job.source_id is None:
            raise ValueError("an ingest job needs a source")
        stored = await self._sources.get(principal, job.source_id)
        if stored is None:
            return  # the source was deleted while the job waited
        source = stored.source

        text = stored.content
        if text is None:
            data, media_type = stored.raw or b"", stored.media_type
            if source.kind is SourceKind.WEBSITE:
                page = await self._fetcher.fetch(source.uri or "")
                data, media_type = page.data, page.media_type
            text = self._extractor.extract(data, media_type=media_type, filename=source.uri)
        if not text.strip():
            raise ValueError("the source has no readable text")

        chunks = chunk_document(source.title, text)
        vectors = await self._embedder.embed_documents([chunk.text_to_embed for chunk in chunks])
        await self._index.put_source(
            principal, self._embedder.model, source.id, list(zip(chunks, vectors, strict=True))
        )
        await self._sources.mark_active(principal, source.id, text)
