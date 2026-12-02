"""A budget of tool calls per caller, counted in Postgres.

Counting is one statement on one row, so two instances serving the same caller
cannot both let the last call through. The database's clock decides which
minute it is, so the instances do not have to agree on the time.

It is a fixed window: a caller can spend one budget at the end of a minute and
another at the start of the next. That is fine for what this is for, which is
to bound what one credential can cost. Smoothing bursts is a gateway's job.
"""

from __future__ import annotations

from yatendi.adapters.outbound.postgres.database import Database
from yatendi.domain.identity import Principal

_COUNT = """
INSERT INTO rate_limits AS seen (tenant_id, subject, window_start, calls)
VALUES (%s, %s, date_trunc('minute', now()), 1)
ON CONFLICT (tenant_id, subject) DO UPDATE SET
    calls = CASE WHEN seen.window_start = EXCLUDED.window_start THEN seen.calls + 1 ELSE 1 END,
    window_start = EXCLUDED.window_start
RETURNING calls
"""


class PostgresRateLimiter:
    def __init__(self, db: Database, calls_per_minute: int) -> None:
        self._db = db
        self._limit = calls_per_minute

    async def allow(self, principal: Principal) -> bool:
        async with self._db.transaction(principal) as conn:
            cursor = await conn.execute(_COUNT, (principal.tenant_id, principal.subject))
            row = await cursor.fetchone()
        return row is not None and row["calls"] <= self._limit
