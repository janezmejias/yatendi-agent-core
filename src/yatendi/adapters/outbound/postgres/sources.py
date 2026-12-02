from __future__ import annotations

from datetime import timedelta
from typing import Any
from uuid import UUID

from yatendi.adapters.outbound.postgres.database import Database
from yatendi.application.ports.job_queue import Job
from yatendi.application.ports.sources_repo import NewSource, StoredSource
from yatendi.domain.identity import Principal
from yatendi.domain.knowledge import Source, SourceKind, SourceStatus, slugify

_COLUMNS = "id, kind, slug, title, uri, status, error"

# Submitting the same document again replaces it and reprocesses it.
_CREATE = f"""
INSERT INTO sources (tenant_id, agent_id, kind, slug, title, uri, media_type, raw)
VALUES (%(tenant)s, %(agent)s, %(kind)s, %(slug)s, %(title)s, %(uri)s, %(media_type)s, %(raw)s)
ON CONFLICT (agent_id, slug) DO UPDATE
    SET kind = EXCLUDED.kind, title = EXCLUDED.title, uri = EXCLUDED.uri,
        media_type = EXCLUDED.media_type, raw = EXCLUDED.raw, content = NULL,
        status = 'processing', error = NULL
RETURNING {_COLUMNS}
"""  # noqa: S608 - a constant column list

_ENQUEUE = "INSERT INTO jobs (tenant_id, agent_id, kind, source_id) VALUES (%s, %s, %s, %s)"

# SKIP LOCKED is what makes this a queue: a second worker does not wait for the
# row the first one is claiming, it takes the next. A job whose worker died
# becomes claimable again once its lock is older than the visibility timeout.
_CLAIM = """
UPDATE jobs
SET status = 'running', attempts = attempts + 1, locked_at = now()
WHERE id = (
    SELECT id FROM jobs
    WHERE (status = 'queued' AND run_after <= now())
       OR (status = 'running' AND locked_at < now() - make_interval(secs => %(visibility)s))
    ORDER BY id
    FOR UPDATE SKIP LOCKED
    LIMIT 1
)
RETURNING id, tenant_id, agent_id, kind, source_id, attempts
"""

_FAIL = """
UPDATE jobs
SET status = CASE WHEN %(retry)s::float8 IS NULL THEN 'failed' ELSE 'queued' END,
    run_after = now() + make_interval(secs => coalesce(%(retry)s::float8, 0)),
    locked_at = NULL,
    last_error = %(error)s
WHERE id = %(id)s
"""


class PostgresSources:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def create(self, principal: Principal, new: NewSource) -> Source:
        params = {
            "tenant": principal.tenant_id,
            "agent": principal.agent_id,
            "kind": new.kind.value,
            "slug": slugify(new.title),
            "title": new.title,
            "uri": new.uri,
            "media_type": new.media_type,
            "raw": new.raw,
        }
        # The source and its job commit together: there is never a source
        # nobody will process, nor a job for a source that was not stored.
        async with self._db.transaction(principal) as conn:
            row = await (await conn.execute(_CREATE, params)).fetchone()
            assert row is not None  # noqa: S101 - INSERT ... RETURNING always returns
            await conn.execute(
                _ENQUEUE, (principal.tenant_id, principal.agent_id, "ingest_source", row["id"])
            )
        return _source(row)

    async def enqueue_catalog_index(self, principal: Principal) -> None:
        async with self._db.transaction(principal) as conn:
            await conn.execute(
                _ENQUEUE, (principal.tenant_id, principal.agent_id, "index_catalog", None)
            )

    async def get(self, principal: Principal, source_id: UUID) -> StoredSource | None:
        query = (
            f"SELECT {_COLUMNS}, media_type, raw, content FROM sources"  # noqa: S608
            " WHERE tenant_id = %s AND id = %s"
        )
        async with self._db.transaction(principal) as conn:
            row = await (await conn.execute(query, (principal.tenant_id, source_id))).fetchone()
        if row is None:
            return None
        raw = bytes(row["raw"]) if row["raw"] is not None else None
        return StoredSource(_source(row), row["media_type"], raw, row["content"])

    async def all(self, principal: Principal) -> list[Source]:
        query = (
            f"SELECT {_COLUMNS} FROM sources"  # noqa: S608
            " WHERE tenant_id = %s AND agent_id = %s ORDER BY created_at, slug"
        )
        async with self._db.transaction(principal) as conn:
            rows = await (
                await conn.execute(query, (principal.tenant_id, principal.agent_id))
            ).fetchall()
        return [_source(row) for row in rows]

    async def mark_active(self, principal: Principal, source_id: UUID, content: str) -> None:
        # The raw upload has served its purpose; the extracted text is what
        # reindexing with a new embedding model starts from.
        query = (
            "UPDATE sources SET content = %s, raw = NULL, status = 'active', error = NULL"
            " WHERE tenant_id = %s AND id = %s"
        )
        async with self._db.transaction(principal) as conn:
            await conn.execute(query, (content, principal.tenant_id, source_id))

    async def mark_error(self, principal: Principal, source_id: UUID, error: str) -> None:
        query = "UPDATE sources SET status = 'error', error = %s WHERE tenant_id = %s AND id = %s"
        async with self._db.transaction(principal) as conn:
            await conn.execute(query, (error[:500], principal.tenant_id, source_id))

    async def active_texts(self, principal: Principal) -> list[tuple[Source, str]]:
        query = (
            f"SELECT {_COLUMNS}, content FROM sources"  # noqa: S608
            " WHERE tenant_id = %s AND agent_id = %s AND status = 'active' ORDER BY slug"
        )
        async with self._db.transaction(principal) as conn:
            rows = await (
                await conn.execute(query, (principal.tenant_id, principal.agent_id))
            ).fetchall()
        return [(_source(row), row["content"]) for row in rows]


class PostgresJobQueue:
    def __init__(self, db: Database, *, visibility_seconds: float = 300.0) -> None:
        self._db = db
        self._visibility = visibility_seconds

    async def claim(self) -> Job | None:
        async with self._db.system() as conn:
            row = await (await conn.execute(_CLAIM, {"visibility": self._visibility})).fetchone()
        return Job(**row) if row else None

    async def complete(self, job: Job) -> None:
        async with self._db.system() as conn:
            await conn.execute(
                "UPDATE jobs SET status = 'done', locked_at = NULL WHERE id = %s", (job.id,)
            )

    async def fail(self, job: Job, error: str, *, retry_in: timedelta | None) -> None:
        retry = retry_in.total_seconds() if retry_in is not None else None
        async with self._db.system() as conn:
            await conn.execute(_FAIL, {"id": job.id, "retry": retry, "error": error[:500]})


def _source(row: dict[str, Any]) -> Source:
    return Source(
        id=row["id"],
        kind=SourceKind(row["kind"]),
        slug=row["slug"],
        title=row["title"],
        uri=row["uri"],
        status=SourceStatus(row["status"]),
        error=row["error"],
    )
