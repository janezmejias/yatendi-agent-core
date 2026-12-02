"""Conversation state in Postgres: history, one turn at a time, idempotent retries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID

from psycopg.types.json import Jsonb

from yatendi.adapters.outbound.postgres.database import Database
from yatendi.application.ports.conversations import (
    AgentProfile,
    AlreadyDone,
    Begun,
    ConversationNotFound,
    IdempotencyKeyReused,
    LeaseLost,
    TurnInProgress,
)
from yatendi.domain.conversation import Message, block_from_json, block_to_json
from yatendi.domain.identity import Principal

# Taking the lease is one UPDATE. Two turns that arrive together both try it;
# the row lock makes the second wait, and when it looks again the lease is held.
_TAKE_LEASE = """
UPDATE conversations
SET lease_holder = %(key)s, lease_expires_at = now() + make_interval(secs => %(seconds)s)
WHERE id = %(conversation)s AND tenant_id = %(tenant)s AND account_id = %(account)s
  AND (lease_expires_at IS NULL OR lease_expires_at < now())
RETURNING id
"""

# The last N turns, oldest first. History is cut between turns, never inside
# one: a tool call and its result always travel together.
_HISTORY = """
SELECT role, content FROM messages
WHERE conversation_id = %(conversation)s
  AND turn_seq IN (SELECT DISTINCT turn_seq FROM messages
                   WHERE conversation_id = %(conversation)s
                   ORDER BY turn_seq DESC LIMIT %(turns)s)
ORDER BY id
"""


class PostgresConversations:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def create(self, principal: Principal, conversation_id: UUID | None = None) -> UUID:
        query = """
            INSERT INTO conversations (id, tenant_id, agent_id, account_id)
            VALUES (coalesce(%s, gen_random_uuid()), %s, %s, %s)
            ON CONFLICT (id) DO NOTHING RETURNING id
        """
        params = (conversation_id, principal.tenant_id, principal.agent_id, principal.account_id)
        async with self._db.transaction(principal) as conn:
            created = await (await conn.execute(query, params)).fetchone()
            if created is not None:
                return UUID(str(created["id"]))
            # The id exists. It is only "the same conversation" if this caller can see it.
            mine = await conn.execute(
                "SELECT id FROM conversations WHERE id = %s AND account_id = %s",
                (conversation_id, principal.account_id),
            )
            if await mine.fetchone() is None:
                raise ConversationNotFound
        assert conversation_id is not None  # noqa: S101 - a generated id never conflicts
        return conversation_id

    async def agent(self, principal: Principal) -> AgentProfile:
        query = """
            SELECT t.name AS business, a.name, a.instructions
            FROM agents a JOIN tenants t ON t.id = a.tenant_id
            WHERE a.id = %s AND a.tenant_id = %s
        """
        async with self._db.transaction(principal) as conn:
            cursor = await conn.execute(query, (principal.agent_id, principal.tenant_id))
            row = await cursor.fetchone()
        if row is None:
            raise ConversationNotFound
        return AgentProfile(**row)

    async def begin_turn(
        self,
        principal: Principal,
        conversation_id: UUID,
        idempotency_key: str,
        request_hash: str,
        *,
        lease_seconds: int,
        history_turns: int,
    ) -> Begun | AlreadyDone:
        scope = {
            "conversation": conversation_id,
            "tenant": principal.tenant_id,
            "account": principal.account_id,
            "key": idempotency_key,
            "hash": request_hash,
        }
        async with self._db.transaction(principal) as conn:
            known = await conn.execute(
                "SELECT status, request_hash, result FROM turns"
                " WHERE conversation_id = %(conversation)s AND idempotency_key = %(key)s",
                scope,
            )
            earlier = await known.fetchone()
            if earlier is not None and earlier["request_hash"] != request_hash:
                raise IdempotencyKeyReused
            if earlier is not None and earlier["status"] == "completed":
                return AlreadyDone(earlier["result"])

            taken = await conn.execute(_TAKE_LEASE, {**scope, "seconds": lease_seconds})
            if await taken.fetchone() is None:
                exists = await conn.execute(
                    "SELECT 1 FROM conversations WHERE id = %(conversation)s"
                    " AND tenant_id = %(tenant)s AND account_id = %(account)s",
                    scope,
                )
                if await exists.fetchone() is None:
                    raise ConversationNotFound
                raise TurnInProgress

            # A turn row left 'running' by a process that died is taken over, not duplicated.
            await conn.execute(
                "INSERT INTO turns"
                " (conversation_id, idempotency_key, tenant_id, account_id, request_hash)"
                " VALUES (%(conversation)s, %(key)s, %(tenant)s, %(account)s, %(hash)s)"
                " ON CONFLICT (conversation_id, idempotency_key) DO UPDATE SET started_at = now()",
                scope,
            )
            history = await conn.execute(_HISTORY, {**scope, "turns": history_turns})
            rows = await history.fetchall()
        return Begun(tuple(_message(row) for row in rows))

    async def complete_turn(
        self,
        principal: Principal,
        conversation_id: UUID,
        idempotency_key: str,
        messages: Sequence[Message],
        result: Mapping[str, Any],
    ) -> None:
        async with self._db.transaction(principal) as conn:
            released = await conn.execute(
                "UPDATE conversations SET lease_holder = NULL, lease_expires_at = NULL"
                " WHERE id = %s AND account_id = %s AND lease_holder = %s RETURNING id",
                (conversation_id, principal.account_id, idempotency_key),
            )
            if await released.fetchone() is None:
                raise LeaseLost
            turn = await conn.execute(
                "UPDATE turns SET status = 'completed', result = %s"
                " WHERE conversation_id = %s AND idempotency_key = %s RETURNING seq",
                (Jsonb(dict(result)), conversation_id, idempotency_key),
            )
            row = await turn.fetchone()
            if row is None:
                raise LeaseLost
            async with conn.cursor() as cursor:
                await cursor.executemany(
                    "INSERT INTO messages"
                    " (conversation_id, tenant_id, account_id, turn_seq, role, content)"
                    " VALUES (%s, %s, %s, %s, %s, %s)",
                    [
                        (
                            conversation_id,
                            principal.tenant_id,
                            principal.account_id,
                            row["seq"],
                            message.role,
                            Jsonb([block_to_json(block) for block in message.content]),
                        )
                        for message in messages
                    ],
                )

    async def abandon_turn(
        self, principal: Principal, conversation_id: UUID, idempotency_key: str
    ) -> None:
        async with self._db.transaction(principal) as conn:
            released = await conn.execute(
                "UPDATE conversations SET lease_holder = NULL, lease_expires_at = NULL"
                " WHERE id = %s AND account_id = %s AND lease_holder = %s RETURNING id",
                (conversation_id, principal.account_id, idempotency_key),
            )
            if await released.fetchone() is not None:
                await conn.execute(
                    "DELETE FROM turns WHERE conversation_id = %s AND idempotency_key = %s"
                    " AND status = 'running'",
                    (conversation_id, idempotency_key),
                )


def _message(row: dict[str, Any]) -> Message:
    return Message(row["role"], tuple(block_from_json(block) for block in row["content"]))
