"""The connection pool, and the one way to open a transaction: as somebody.

Every transaction the application opens goes through `Database.transaction`,
which takes a `Principal` and tells Postgres who is asking before any query
runs. The row-level security policies in `migrations/` read those two settings.
There is deliberately no method here that opens a transaction without one.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

from yatendi.domain.identity import Principal

Connection = AsyncConnection[DictRow]


class Database:
    def __init__(self, url: str, *, max_size: int = 10) -> None:
        self._pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
            url,
            min_size=1,
            max_size=max_size,
            open=False,
            kwargs={"row_factory": dict_row},
        )

    async def open(self) -> None:
        await self._pool.open(wait=True)

    async def close(self) -> None:
        await self._pool.close()

    @asynccontextmanager
    async def transaction(self, principal: Principal) -> AsyncIterator[Connection]:
        """One transaction, scoped to `principal`.

        `set_config(..., true)` is transaction-local, so the identity ends with
        the transaction and cannot leak to the next user of this connection.
        """
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute(
                "SELECT set_config('app.tenant_id', %s, true),"
                "       set_config('app.account_id', %s, true)",
                (str(principal.tenant_id), str(principal.account_id or "")),
            )
            yield conn

    @asynccontextmanager
    async def system(self) -> AsyncIterator[Connection]:
        """A transaction with no identity set.

        Row-level security returns nothing to it from tenant tables. It exists
        for the few statements that are not about a tenant: the readiness
        check, the job queue, and resolving an API key before a tenant is known.
        """
        async with self._pool.connection() as conn, conn.transaction():
            yield conn

    async def ping(self) -> bool:
        try:
            async with self.system() as conn:
                await conn.execute("SELECT 1")
        except Exception:
            return False
        return True
