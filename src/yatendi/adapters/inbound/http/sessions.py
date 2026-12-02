"""Session tokens for the chat: a signed, short-lived statement of who the customer is.

The business's own backend would mint one after its login (here a command does,
see `python -m yatendi session`). The chat API only verifies it. The account
comes out of the verified token and from nowhere else.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID

import jwt

from yatendi.domain.identity import CUSTOMER_SCOPES, ActorKind, Principal, Scope, parse_scopes

_ALGORITHM = "HS256"
_AUDIENCE = "yatendi-chat"
_REQUIRED = ["exp", "iat", "aud", "sub", "tid", "aid", "scope"]


class SessionTokens:
    def __init__(self, signing_key: str, ttl_seconds: int = 3600) -> None:
        self._key = signing_key
        self._ttl = ttl_seconds

    def mint(
        self,
        *,
        tenant_id: UUID,
        agent_id: UUID,
        account_id: UUID,
        scopes: frozenset[Scope] = CUSTOMER_SCOPES,
        ttl_seconds: int | None = None,
    ) -> str:
        now = datetime.now(UTC)
        claims = {
            "aud": _AUDIENCE,
            "sub": str(account_id),
            "tid": str(tenant_id),
            "aid": str(agent_id),
            "scope": " ".join(sorted(scope.value for scope in scopes)),
            "iat": now,
            "exp": now + timedelta(seconds=self._ttl if ttl_seconds is None else ttl_seconds),
        }
        return jwt.encode(claims, self._key, algorithm=_ALGORITHM)

    def verify(self, token: str) -> Principal | None:
        try:
            # `algorithms` is a fixed list: the token does not get to choose how
            # it is verified, which is what rules out `alg: none`.
            claims = jwt.decode(
                token,
                self._key,
                algorithms=[_ALGORITHM],
                audience=_AUDIENCE,
                options={"require": _REQUIRED},
            )
            return Principal(
                tenant_id=UUID(claims["tid"]),
                agent_id=UUID(claims["aid"]),
                account_id=UUID(claims["sub"]),
                # A session is a customer: it can never carry more than a customer may do.
                scopes=parse_scopes(str(claims["scope"]).split()) & CUSTOMER_SCOPES,
                kind=ActorKind.SESSION,
                subject=f"session:{claims['sub']}",
            )
        except (jwt.InvalidTokenError, ValueError, TypeError):
            return None
