"""Turning a presented API key into a Principal.

Every door that accepts API keys (MCP, A2A, the knowledge endpoints) calls
this one function, so there is one implementation of "is this key valid and
what may it do".
"""

from __future__ import annotations

from yatendi.application.ports.api_keys import ApiKeyDirectory
from yatendi.domain.identity import (
    ActorKind,
    Principal,
    parse_scopes,
    secret_matches,
    split_api_key,
)


class ApiKeyAuthenticator:
    def __init__(self, directory: ApiKeyDirectory) -> None:
        self._directory = directory

    async def authenticate(self, token: str) -> Principal | None:
        parts = split_api_key(token)
        if parts is None:
            return None  # malformed: rejected without touching the database
        key_id, secret = parts
        record = await self._directory.find(key_id)
        if record is None or not secret_matches(secret, record.secret_hash):
            return None
        return Principal(
            tenant_id=record.tenant_id,
            agent_id=record.agent_id,
            account_id=record.account_id,
            scopes=parse_scopes(record.scopes),
            kind=ActorKind(record.kind),
            subject=key_id,
        )
