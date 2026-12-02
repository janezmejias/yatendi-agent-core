"""The composition root.

The only module that knows both the ports and the adapters that implement
them. Everything else receives its dependencies; nothing else constructs them.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from yatendi.adapters.inbound.http.app import create_app
from yatendi.adapters.outbound.postgres.catalog import PostgresCatalog
from yatendi.adapters.outbound.postgres.database import Database
from yatendi.adapters.outbound.postgres.orders import PostgresAuditLog, PostgresOrders
from yatendi.application.ports.clock import Clock, SystemClock
from yatendi.application.tools.invoices import invoice_tools
from yatendi.application.tools.orders import order_tools
from yatendi.application.tools.place_order import place_order_tools
from yatendi.application.tools.registry import ToolRegistry
from yatendi.application.tools.shipping import shipping_tools
from yatendi.application.tools.stock import stock_tools
from yatendi.bootstrap.settings import Settings


def build_registry(
    db: Database, clock: Clock, *, tool_timeout_seconds: float = 10.0
) -> ToolRegistry:
    """Every tool the system has, wired to Postgres. One registry serves all three doors."""
    catalog = PostgresCatalog(db)
    orders = PostgresOrders(db)
    return ToolRegistry(
        [
            *stock_tools(catalog),
            *order_tools(orders),
            *invoice_tools(orders, clock),
            *shipping_tools(catalog, orders),
            *place_order_tools(catalog, orders),
        ],
        audit=PostgresAuditLog(db),
        timeout_seconds=tool_timeout_seconds,
    )


def build_app(settings: Settings) -> FastAPI:
    database = Database(settings.database_url, max_size=settings.db_pool_max_size)
    build_registry(database, SystemClock(), tool_timeout_seconds=settings.tool_timeout_seconds)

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
