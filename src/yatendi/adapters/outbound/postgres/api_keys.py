"""API keys: looked up by the application, managed by the owner.

The application role has no privilege on the `api_keys` table. It resolves one
key at a time through `app.resolve_api_key`, a SECURITY DEFINER function, so a
bug or an injected query in the application cannot list keys or read hashes in
bulk. Creating, listing and revoking keys are owner operations and run from
the command line on the owner connection.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg

from yatendi.adapters.outbound.postgres.database import Database
from yatendi.application.ports.api_keys import ApiKeyRecord
from yatendi.domain.identity import ActorKind, Scope, new_api_key


class PostgresApiKeys:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def find(self, key_id: str) -> ApiKeyRecord | None:
        async with self._db.system() as conn:
            cursor = await conn.execute("SELECT * FROM app.resolve_api_key(%s)", (key_id,))
            row = await cursor.fetchone()
        if row is None:
            return None
        return ApiKeyRecord(
            tenant_id=row["tenant_id"],
            agent_id=row["agent_id"],
            account_id=row["account_id"],
            kind=row["kind"],
            secret_hash=bytes(row["secret_hash"]),
            scopes=tuple(row["scopes"]),
        )


# --- owner operations (synchronous: they run from the CLI) -----------------------


class UnknownSubject(Exception):
    pass


@dataclass(frozen=True, slots=True)
class Subject:
    """A tenant's agent and, optionally, one of its customer accounts."""

    tenant_id: UUID
    agent_id: UUID
    account_id: UUID | None


@dataclass(frozen=True, slots=True)
class KeySummary:
    key_id: str
    kind: str
    label: str
    account_number: str | None
    scopes: list[str]
    created_at: datetime
    revoked_at: datetime | None


def find_subject(
    conn: psycopg.Connection[Any], tenant_slug: str, account_number: str | None
) -> Subject:
    row = conn.execute(
        "SELECT t.id, a.id FROM tenants t JOIN agents a ON a.tenant_id = t.id"
        " WHERE t.slug = %s ORDER BY a.name LIMIT 1",
        (tenant_slug,),
    ).fetchone()
    if row is None:
        raise UnknownSubject(f"no tenant with slug {tenant_slug!r}")
    account_id = None
    if account_number is not None:
        account = conn.execute(
            "SELECT id FROM accounts WHERE tenant_id = %s AND account_number = %s",
            (row[0], account_number),
        ).fetchone()
        if account is None:
            raise UnknownSubject(f"no account {account_number!r} in {tenant_slug!r}")
        account_id = account[0]
    return Subject(tenant_id=row[0], agent_id=row[1], account_id=account_id)


def create_key(
    conn: psycopg.Connection[Any],
    subject: Subject,
    *,
    scopes: frozenset[Scope],
    kind: ActorKind,
    label: str,
) -> str:
    """Create a key and return the full token. This is the only time it exists in the clear."""
    key = new_api_key()
    conn.execute(
        "INSERT INTO api_keys (key_id, tenant_id, agent_id, account_id, kind, label,"
        " secret_hash, scopes) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
        (
            key.key_id,
            subject.tenant_id,
            subject.agent_id,
            subject.account_id,
            kind.value,
            label,
            key.secret_hash,
            sorted(scope.value for scope in scopes),
        ),
    )
    return key.token


def list_keys(conn: psycopg.Connection[Any], tenant_slug: str) -> list[KeySummary]:
    rows = conn.execute(
        "SELECT k.key_id, k.kind, k.label, c.account_number, k.scopes, k.created_at, k.revoked_at"
        " FROM api_keys k JOIN tenants t ON t.id = k.tenant_id"
        " LEFT JOIN accounts c ON c.id = k.account_id"
        " WHERE t.slug = %s ORDER BY k.created_at",
        (tenant_slug,),
    ).fetchall()
    return [KeySummary(*row) for row in rows]


def revoke_key(conn: psycopg.Connection[Any], key_id: str) -> bool:
    revoked = conn.execute(
        "UPDATE api_keys SET revoked_at = now() WHERE key_id = %s AND revoked_at IS NULL",
        (key_id,),
    )
    return revoked.rowcount == 1
