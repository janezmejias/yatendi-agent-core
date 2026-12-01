"""The composition root.

The only module that knows both the ports and the adapters that implement
them. Everything else receives its dependencies; nothing else constructs them.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from yatendi.adapters.inbound.http.app import create_app
from yatendi.adapters.outbound.postgres.database import Database
from yatendi.bootstrap.settings import Settings


def build_app(settings: Settings) -> FastAPI:
    database = Database(settings.database_url, max_size=settings.db_pool_max_size)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await database.open()
        try:
            yield
        finally:
            await database.close()

    app = create_app(ready=database.ping)
    app.router.lifespan_context = lifespan
    return app
