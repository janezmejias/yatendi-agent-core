"""The composition root.

The only module that knows both the ports and the adapters that implement
them. Everything else receives its dependencies; nothing else constructs them.
Swapping Postgres, the embedding model or the reranker is a change here and
nowhere else.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI

from yatendi.adapters.inbound.a2a.server import A2aDoor
from yatendi.adapters.inbound.http.app import create_app
from yatendi.adapters.inbound.http.deps import HttpDeps
from yatendi.adapters.inbound.http.sessions import SessionTokens
from yatendi.adapters.inbound.mcp.server import McpDoor
from yatendi.adapters.outbound.embeddings.hashing import HashingEmbedder
from yatendi.adapters.outbound.embeddings.local import LocalEmbedder
from yatendi.adapters.outbound.fetch.extract import FileTextExtractor
from yatendi.adapters.outbound.fetch.web import SafePageFetcher
from yatendi.adapters.outbound.knowledge.prompt import PromptKnowledge
from yatendi.adapters.outbound.knowledge.retrieved import RetrievedKnowledge
from yatendi.adapters.outbound.model.scripted import ScriptedModel
from yatendi.adapters.outbound.postgres.api_keys import PostgresApiKeys
from yatendi.adapters.outbound.postgres.catalog import PostgresCatalog
from yatendi.adapters.outbound.postgres.conversations import PostgresConversations
from yatendi.adapters.outbound.postgres.database import Database
from yatendi.adapters.outbound.postgres.index import PostgresSearchIndex
from yatendi.adapters.outbound.postgres.orders import PostgresAuditLog, PostgresOrders
from yatendi.adapters.outbound.postgres.rate_limits import PostgresRateLimiter
from yatendi.adapters.outbound.postgres.sources import PostgresJobQueue, PostgresSources
from yatendi.adapters.outbound.rerank.cross_encoder import CrossEncoderReranker
from yatendi.adapters.outbound.rerank.overlap import OverlapReranker
from yatendi.adapters.outbound.telemetry.logs import JsonLogTraces
from yatendi.application.agent.turn import Agent, TurnLimits
from yatendi.application.identity import ApiKeyAuthenticator
from yatendi.application.ingestion.service import Ingestion
from yatendi.application.ingestion.worker import Worker
from yatendi.application.ports.chat_model import ChatModel
from yatendi.application.ports.clock import Clock, SystemClock
from yatendi.application.ports.content import PageFetcher
from yatendi.application.ports.embedder import Embedder
from yatendi.application.ports.knowledge_store import KnowledgeStore
from yatendi.application.ports.reranker import Reranker
from yatendi.application.retrieval.pipeline import Retriever
from yatendi.application.tools.invoices import invoice_tools
from yatendi.application.tools.orders import order_tools
from yatendi.application.tools.place_order import place_order_tools
from yatendi.application.tools.registry import ToolRegistry
from yatendi.application.tools.search import search_tools
from yatendi.application.tools.shipping import shipping_tools
from yatendi.application.tools.stock import stock_tools
from yatendi.bootstrap.settings import Settings


@dataclass(frozen=True)
class Services:
    settings: Settings
    db: Database
    clock: Clock
    retriever: Retriever
    knowledge: KnowledgeStore
    registry: ToolRegistry
    agent: Agent
    api_keys: ApiKeyAuthenticator
    sessions: SessionTokens
    ingestion: Ingestion
    worker: Worker


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "hashing":
        return HashingEmbedder()
    return LocalEmbedder(settings.embedding_model, settings.model_cache_dir)


def build_reranker(settings: Settings) -> Reranker | None:
    if settings.reranker == "none":
        return None
    if settings.reranker == "lexical-overlap":
        return OverlapReranker()
    return CrossEncoderReranker(settings.reranker_model, settings.model_cache_dir)


def build_chat_model(settings: Settings) -> ChatModel:
    key = settings.anthropic_api_key
    if settings.chat_model == "scripted" or key is None:
        return ScriptedModel()
    from yatendi.adapters.outbound.model.anthropic_api import AnthropicModel

    return AnthropicModel(
        api_key=key.get_secret_value(),
        model=settings.anthropic_model,
        max_tokens=settings.anthropic_max_tokens,
        effort=settings.anthropic_effort,
        timeout_seconds=settings.anthropic_timeout_seconds,
        max_retries=settings.anthropic_max_retries,
    )


def build_services(
    settings: Settings,
    *,
    db: Database | None = None,
    clock: Clock | None = None,
    embedder: Embedder | None = None,
    fetcher: PageFetcher | None = None,
    model: ChatModel | None = None,
) -> Services:
    db = db or Database(settings.database_url, max_size=settings.db_pool_max_size)
    clock = clock or SystemClock()
    embedder = embedder or build_embedder(settings)

    catalog = PostgresCatalog(db)
    orders = PostgresOrders(db)
    sources = PostgresSources(db)
    index = PostgresSearchIndex(db)

    retriever = Retriever(index, embedder, build_reranker(settings))
    # The decision in one line: everything in the prompt, or retrieve what matches.
    knowledge: KnowledgeStore = (
        PromptKnowledge(sources)
        if settings.knowledge_mode == "prompt"
        else RetrievedKnowledge(retriever)
    )

    # One registry. The chat loop, the MCP server and the A2A card all read it.
    registry = ToolRegistry(
        [
            *search_tools(retriever, catalog, knowledge),
            *stock_tools(catalog),
            *order_tools(orders),
            *invoice_tools(orders, clock),
            *shipping_tools(catalog, orders),
            *place_order_tools(catalog, orders),
        ],
        audit=PostgresAuditLog(db),
        limiter=PostgresRateLimiter(db, settings.tool_calls_per_minute),
        timeout_seconds=settings.tool_timeout_seconds,
    )
    agent = Agent(
        model=model or build_chat_model(settings),
        registry=registry,
        conversations=PostgresConversations(db),
        knowledge=knowledge,
        orders=orders,
        clock=clock,
        traces=JsonLogTraces(),
        limits=TurnLimits(
            max_steps=settings.turn_max_steps,
            history_turns=settings.history_window_turns,
            lease_seconds=settings.turn_lease_seconds,
            deadline_seconds=settings.turn_deadline_seconds,
        ),
    )
    worker = Worker(
        queue=PostgresJobQueue(db),
        sources=sources,
        catalog=catalog,
        index=index,
        embedder=embedder,
        extractor=FileTextExtractor(),
        fetcher=fetcher or SafePageFetcher(),
    )
    return Services(
        settings=settings,
        db=db,
        clock=clock,
        retriever=retriever,
        knowledge=knowledge,
        registry=registry,
        agent=agent,
        api_keys=ApiKeyAuthenticator(PostgresApiKeys(db)),
        sessions=SessionTokens(
            settings.session_signing_key.get_secret_value(), settings.session_ttl_seconds
        ),
        ingestion=Ingestion(sources),
        worker=worker,
    )


def http_app(services: Services) -> FastAPI:
    return create_app(
        HttpDeps(
            ready=services.db.ping,
            agent=services.agent,
            ingestion=services.ingestion,
            api_keys=services.api_keys,
            sessions=services.sessions,
        ),
        mcp=McpDoor(
            services.registry,
            services.api_keys,
            allowed_origins=services.settings.mcp_allowed_origins,
        ),
        a2a=A2aDoor(
            services.agent,
            services.registry,
            services.api_keys,
            public_url=services.settings.public_base_url,
        ),
    )


def build_app(settings: Settings) -> FastAPI:
    services = build_services(settings)
    app = http_app(services)
    serving = app.router.lifespan_context  # what the doors themselves need running

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await services.db.open()
        try:
            async with serving(app):
                yield
        finally:
            await services.db.close()

    app.router.lifespan_context = lifespan
    return app
