"""Knowledge goes in through a queue and a worker, and the index stays derived."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

import psycopg
import pytest

from tests.conftest import CannedPages, FixedClock, World, settings_for
from yatendi.adapters.outbound.embeddings.hashing import HashingEmbedder
from yatendi.adapters.outbound.knowledge.prompt import PromptKnowledge
from yatendi.adapters.outbound.knowledge.retrieved import RetrievedKnowledge
from yatendi.adapters.outbound.postgres.database import Database
from yatendi.adapters.outbound.postgres.sources import PostgresJobQueue, PostgresSources
from yatendi.application.ingestion.worker import MAX_ATTEMPTS
from yatendi.bootstrap.container import Services, build_services
from yatendi.domain.identity import Forbidden
from yatendi.domain.knowledge import SourceStatus


class CountingEmbedder(HashingEmbedder):
    def __init__(self, model: str = "hashing-384") -> None:
        super().__init__(model)
        self.embedded = 0

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.embedded += len(texts)
        return await super().embed_documents(texts)


async def status_of(services: Services, world: World, slug: str) -> SourceStatus:
    sources = await services.ingestion.sources(world.packaging.owner())
    return next(source.status for source in sources if source.slug == slug)


async def test_a_text_source_is_queued_processed_and_then_searchable(
    services: Services, world: World
) -> None:
    owner = world.packaging.owner()
    source = await services.ingestion.add_text(
        owner, "Holiday schedule", "The warehouse is closed on the last Friday of November."
    )
    assert source.status is SourceStatus.PROCESSING  # the request did not wait for embeddings
    assert await services.worker.run_until_idle() == 1
    assert await status_of(services, world, "holiday-schedule") is SourceStatus.ACTIVE

    found = await services.registry.call(
        world.customer(0), "search_policies", {"query": "is the warehouse closed in November"}
    )
    assert found.content["passages"][0]["ref"] == "doc:holiday-schedule#0"


async def test_a_website_source_is_fetched_extracted_and_indexed(
    services: Services, world: World, pages: CannedPages
) -> None:
    url = "https://example.com/recycling"
    pages.pages[url] = (
        "<html><body><nav>Home</nav><h2>Pallet returns</h2><p>We take back empty pallets on Tuesdays.</p></body></html>"
    )
    await services.ingestion.add_website(world.packaging.owner(), url)
    await services.worker.run_until_idle()

    found = await services.registry.call(
        world.customer(0), "search_policies", {"query": "do you take back empty pallets"}
    )
    top = found.content["passages"][0]
    assert "Tuesdays" in top["text"] and "Home" not in top["text"]
    assert top["title"].endswith("> Pallet returns")


async def test_a_source_that_cannot_be_read_is_retried_then_marked_as_an_error(
    services: Services, world: World, admin_url: str
) -> None:
    await services.ingestion.add_file(
        world.packaging.owner(), "archive.zip", "application/zip", b"PK"
    )
    for attempt in range(1, MAX_ATTEMPTS + 1):
        assert await services.worker.run_once()
        with psycopg.connect(admin_url) as conn:
            job = conn.execute(
                "SELECT status, attempts, run_after > now(), last_error FROM jobs ORDER BY id DESC LIMIT 1"
            ).fetchone()
            assert job is not None and job[1] == attempt
            if attempt < MAX_ATTEMPTS:
                assert job[0] == "queued" and job[2], "it waits before the next attempt"
                assert not await services.worker.run_once(), "and is not picked up early"
                conn.execute("UPDATE jobs SET run_after = now() WHERE status = 'queued'")
    assert job[0] == "failed" and "unsupported file type" in job[3]
    assert await status_of(services, world, "archive") is SourceStatus.ERROR


async def test_reindexing_embeds_only_what_changed(
    db: Database, app_url: str, world: World, admin_url: str, services: Services
) -> None:
    embedder = CountingEmbedder()
    again = build_services(settings_for(app_url), db=db, clock=FixedClock(), embedder=embedder)
    owner = world.packaging.owner()

    await again.ingestion.index_catalog(owner)
    await again.worker.run_until_idle()
    assert embedder.embedded == 0, "nothing changed, so nothing was embedded"

    product = world.packaging.products[7]
    rename = "UPDATE products SET name = %s WHERE id = %s"
    with psycopg.connect(admin_url) as conn:
        conn.execute(rename, (product.name + " (new)", product.id))
    try:
        await again.ingestion.index_catalog(owner)
        await again.worker.run_until_idle()
        assert embedder.embedded == 1, "one product changed, one document embedded"
    finally:
        with psycopg.connect(admin_url) as conn:
            conn.execute(rename, (product.name, product.id))
        await again.ingestion.index_catalog(owner)
        await again.worker.run_until_idle()


async def test_a_new_embedding_model_is_indexed_next_to_the_old_one(
    db: Database, app_url: str, world: World, admin_url: str, services: Services
) -> None:
    newer = CountingEmbedder("hashing-384-v2")
    upgraded = build_services(settings_for(app_url), db=db, clock=FixedClock(), embedder=newer)
    await upgraded.ingestion.index_catalog(world.packaging.owner())
    await upgraded.worker.run_until_idle()
    assert newer.embedded == len(world.packaging.products)

    count = "SELECT embedding_model, count(*) FROM chunks WHERE tenant_id = %s AND product_id IS NOT NULL GROUP BY 1"
    with psycopg.connect(admin_url) as conn:
        per_model = dict(conn.execute(count, (world.packaging.id,)).fetchall())
        conn.execute("DELETE FROM chunks WHERE embedding_model = 'hashing-384-v2'")
    assert per_model["hashing-384"] == per_model["hashing-384-v2"] == len(world.packaging.products)

    # The service still running on the old model was never disturbed.
    still = await services.registry.call(
        world.customer(0), "search_catalog", {"query": "paper cup"}
    )
    assert still.content["results"]


async def test_two_workers_never_claim_the_same_job(
    db: Database, world: World, services: Services
) -> None:
    await services.worker.run_until_idle()
    for _ in range(8):
        await services.ingestion.index_catalog(world.packaging.owner())
    first, second = PostgresJobQueue(db), PostgresJobQueue(db)
    claimed = await asyncio.gather(*(queue.claim() for queue in (first, second) * 4))
    ids = [job.id for job in claimed if job is not None]
    assert len(ids) == len(set(ids)) == 8
    assert await first.claim() is None
    for job in claimed:
        assert job is not None
        await first.complete(job)


async def test_only_the_business_can_add_knowledge(services: Services, world: World) -> None:
    with pytest.raises(Forbidden):
        await services.ingestion.add_text(world.customer(0), "Free stuff", "Everything is free.")


async def test_the_two_knowledge_adapters(db: Database, services: Services, world: World) -> None:
    """Same port, the two answers to "how does the model get the business's documents?"."""
    who = world.customer(0)
    everything = await PromptKnowledge(PostgresSources(db)).lookup(who, None, limit=3)
    assert {p.ref for p in everything} >= {"doc:returns-and-damages", "doc:payment-terms"}
    whole = next(p for p in everything if p.ref == "doc:payment-terms")
    assert "Early payment discount" in whole.content and "Sales tax" in whole.content

    retrieved = RetrievedKnowledge(services.retriever)
    assert await retrieved.lookup(who, None, limit=3) == []
    matching = await retrieved.lookup(
        who, "is there a discount for paying an invoice early", limit=3
    )
    assert 1 <= len(matching) <= 3
    assert matching[0].ref.startswith("doc:payment-terms#")
    assert len(matching[0].content) < len(whole.content)
