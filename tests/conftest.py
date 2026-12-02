"""Shared fixtures.

Integration tests run against a real Postgres with pgvector, never a simulation
of one: the isolation guarantees under test live in the database. If
TEST_ADMIN_DATABASE_URL is set the tests create a scratch database on that
server; otherwise they start a throwaway container.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path

import psycopg
import pytest
import pytest_asyncio
from psycopg import sql
from psycopg.conninfo import make_conninfo

from seed.accounts import SeededAccount
from seed.load import SeededTenant, index, load
from yatendi.adapters.outbound.postgres.database import Database
from yatendi.adapters.outbound.postgres.migrations import APP_ROLE, migrate
from yatendi.application.ports.audit_log import AuditEntry
from yatendi.application.ports.content import Fetched
from yatendi.bootstrap.container import Services, build_services
from yatendi.bootstrap.settings import Settings
from yatendi.domain.identity import CUSTOMER_SCOPES, ActorKind, Principal, Scope

ROOT = Path(__file__).parents[1]
TODAY = date(2026, 6, 15)
APP_PASSWORD = os.environ.get("APP_DB_PASSWORD", "app-local-only")
IMAGE = "pgvector/pgvector:0.8.7-pg18"


class FixedClock:
    def now(self) -> datetime:
        return datetime.combine(TODAY, time(12), UTC)


class MemoryAudit:
    def __init__(self) -> None:
        self.entries: list[tuple[Principal, AuditEntry]] = []

    async def record(self, principal: Principal, entry: AuditEntry) -> None:
        self.entries.append((principal, entry))


class Budget:
    """A rate limiter that allows a fixed number of calls, or all of them."""

    def __init__(self, calls: int | None = None) -> None:
        self.left = calls

    async def allow(self, principal: Principal) -> bool:
        if self.left is None:
            return True
        self.left -= 1
        return self.left >= 0


class CannedPages:
    """A page fetcher that never touches the network."""

    def __init__(self) -> None:
        self.pages: dict[str, str] = {}

    async def fetch(self, url: str) -> Fetched:
        if url not in self.pages:
            raise ValueError(f"cannot fetch {url}")
        return Fetched("text/html", self.pages[url].encode())


def settings_for(app_url: str, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "database_url": app_url,
        "session_signing_key": "test-only-signing-key-0123456789abcdef",
        "embedder": "hashing",
        "reranker": "lexical-overlap",
        "chat_model": "scripted",
        # Many tests share a few callers. The budget has its own tests.
        "tool_calls_per_minute": 1_000_000,
        "_env_file": None,
    }
    return Settings(**{**values, **overrides})  # type: ignore[arg-type]


@dataclass(frozen=True)
class World:
    """The seeded data, and principals for the people in it."""

    packaging: SeededTenant
    janitorial: SeededTenant

    def customer(self, index: int = 0, tenant: SeededTenant | None = None) -> Principal:
        tenant = tenant or self.packaging
        return Principal(
            tenant_id=tenant.id,
            agent_id=tenant.agent_id,
            account_id=tenant.accounts[index].id,
            scopes=CUSTOMER_SCOPES,
            kind=ActorKind.SESSION,
            subject=f"test:{tenant.accounts[index].account.account_number}",
        )

    def business(self, *scopes: Scope, tenant: SeededTenant | None = None) -> Principal:
        tenant = tenant or self.packaging
        return Principal(
            tenant_id=tenant.id,
            agent_id=tenant.agent_id,
            account_id=None,
            scopes=frozenset(scopes),
            kind=ActorKind.API_KEY,
            subject="test:business",
        )

    def account(self, index: int = 0, tenant: SeededTenant | None = None) -> SeededAccount:
        return (tenant or self.packaging).accounts[index]


@pytest.fixture(scope="session")
def admin_url() -> Iterator[str]:
    server = os.environ.get("TEST_ADMIN_DATABASE_URL")
    container = None
    if server is None:
        from testcontainers.community.postgres import PostgresContainer

        container = PostgresContainer(IMAGE, driver=None)
        container.start()
        server = container.get_connection_url()

    name = f"yatendi_test_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(server, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    try:
        yield make_conninfo(server, dbname=name)
    finally:
        with psycopg.connect(server, autocommit=True) as conn:
            conn.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))
        if container is not None:
            container.stop()


@pytest.fixture(scope="session")
def app_url(admin_url: str) -> str:
    return make_conninfo(admin_url, user=APP_ROLE, password=APP_PASSWORD)


@pytest.fixture(scope="session")
def world(admin_url: str) -> World:
    migrate(admin_url, ROOT / "migrations", APP_PASSWORD)
    with psycopg.connect(admin_url) as conn:
        packaging, janitorial = load(conn, TODAY)
    return World(packaging=packaging, janitorial=janitorial)


@pytest_asyncio.fixture(scope="session")
async def db(app_url: str, world: World) -> AsyncIterator[Database]:
    database = Database(app_url, max_size=5)
    await database.open()
    yield database
    await database.close()


@pytest.fixture(scope="session")
def pages() -> CannedPages:
    return CannedPages()


@pytest_asyncio.fixture(scope="session")
async def services(db: Database, app_url: str, world: World, pages: CannedPages) -> Services:
    """The whole application wired to the test database, with deterministic models."""
    built = build_services(settings_for(app_url), db=db, clock=FixedClock(), fetcher=pages)
    await index(built, [world.packaging, world.janitorial])
    return built
