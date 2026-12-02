"""The whole service behind its HTTP interface, driven in-process.

Requests go through the real ASGI app, the real authentication and the real
database. Only the model is the scripted stand-in.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable

import httpx
import psycopg
import pytest
import pytest_asyncio
from fastapi import FastAPI

from tests.conftest import World
from yatendi.adapters.outbound.postgres import api_keys
from yatendi.bootstrap.container import Services, http_app
from yatendi.domain.identity import ActorKind, Scope, split_api_key

Headers = dict[str, str]


def key_id_of(token: str) -> str:
    parts = split_api_key(token)
    assert parts is not None
    return parts[0]


def audited(admin_url: str, token: str) -> list[tuple[str, str, str | None]]:
    """(tool, outcome, account) of every tool call made with a key, read as the owner."""
    with psycopg.connect(admin_url) as conn:
        rows = conn.execute(
            "SELECT tool, outcome, account_id::text FROM audit_log WHERE subject = %s ORDER BY id",
            (key_id_of(token),),
        ).fetchall()
    return [(row[0], row[1], row[2]) for row in rows]


@pytest_asyncio.fixture(scope="session")
async def app(services: Services) -> AsyncIterator[FastAPI]:
    application = http_app(services)
    started, stop = asyncio.Event(), asyncio.Event()

    async def serve() -> None:
        # Startup and shutdown in one task, the way a server runs them.
        async with application.router.lifespan_context(application):
            started.set()
            await stop.wait()

    serving = asyncio.create_task(serve())
    ready = asyncio.create_task(started.wait())
    await asyncio.wait({serving, ready}, return_when=asyncio.FIRST_COMPLETED)
    if serving.done():
        ready.cancel()
        serving.result()  # startup failed: say why now, not at the first request
    yield application
    stop.set()
    await serving


@pytest_asyncio.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        yield http


@pytest.fixture
def session(services: Services, world: World) -> Callable[..., Headers]:
    """Headers of a customer signed in to the chat."""

    def headers(index: int = 0, **mint: object) -> Headers:
        token = services.sessions.mint(
            tenant_id=world.packaging.id,
            agent_id=world.packaging.agent_id,
            account_id=world.account(index).id,
            **mint,  # type: ignore[arg-type]
        )
        return {"Authorization": f"Bearer {token}"}

    return headers


@pytest.fixture
def api_key(admin_url: str, world: World) -> Callable[..., str]:
    """Create an API key the way the command line does, and return the token."""

    def create(
        *scopes: Scope, account: int | None = None, kind: ActorKind = ActorKind.API_KEY
    ) -> str:
        number = None if account is None else world.account(account).account.account_number
        with psycopg.connect(admin_url) as conn:
            subject = api_keys.find_subject(conn, world.packaging.slug, number)
            return api_keys.create_key(
                conn, subject, scopes=frozenset(scopes), kind=kind, label="test"
            )

    return create
