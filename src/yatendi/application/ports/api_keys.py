from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID


@dataclass(frozen=True, slots=True)
class ApiKeyRecord:
    tenant_id: UUID
    agent_id: UUID
    account_id: UUID | None
    kind: str
    secret_hash: bytes
    scopes: Sequence[str]


class ApiKeyDirectory(Protocol):
    async def find(self, key_id: str) -> ApiKeyRecord | None:
        """The key with this public id, unless it was revoked."""
        ...
