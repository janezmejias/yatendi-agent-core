"""What the HTTP door is given, and how a request becomes a Principal."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Annotated, cast

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from yatendi.adapters.inbound.http.sessions import SessionTokens
from yatendi.application.agent.turn import Agent
from yatendi.application.identity import ApiKeyAuthenticator
from yatendi.application.ingestion.service import Ingestion
from yatendi.domain.identity import Principal


@dataclass(frozen=True, slots=True)
class HttpDeps:
    ready: Callable[[], Awaitable[bool]]
    agent: Agent
    ingestion: Ingestion
    api_keys: ApiKeyAuthenticator
    sessions: SessionTokens


class Unauthorized(Exception):
    """No credential, or one that does not verify. The reply never says which."""


def _deps(request: Request) -> HttpDeps:
    return cast(HttpDeps, request.app.state.deps)


Deps = Annotated[HttpDeps, Depends(_deps)]

_bearer = HTTPBearer(
    auto_error=False,
    description="A session token for a signed-in customer, or an API key (`ak_...`).",
)


async def _authenticate(
    deps: Deps, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]
) -> Principal:
    """The only place in this door that looks at a credential."""
    token = credentials.credentials if credentials else ""
    if token.startswith("ak_"):
        principal = await deps.api_keys.authenticate(token)
    else:
        principal = deps.sessions.verify(token)
    if principal is None:
        raise Unauthorized
    return principal


Caller = Annotated[Principal, Depends(_authenticate)]
