"""Reading a credential off a request. Every door does it the same way."""

from __future__ import annotations

from starlette.requests import Request
from starlette.responses import JSONResponse

from yatendi.application.identity import ApiKeyAuthenticator
from yatendi.domain.identity import Principal


def bearer_token(authorization: str | None) -> str | None:
    """The token of an `Authorization: Bearer <token>` header, or None."""
    scheme, _, token = (authorization or "").partition(" ")
    token = token.strip()
    return token if scheme.lower() == "bearer" and token else None


async def api_key_caller(request: Request, api_keys: ApiKeyAuthenticator) -> Principal | None:
    """Who the request's API key says is calling, or None without a valid key."""
    return await api_keys.authenticate(bearer_token(request.headers.get("authorization")) or "")


def problem(status: int, error: str, message: str, **headers: str) -> JSONResponse:
    """How a door refuses a request before its own protocol starts."""
    return JSONResponse({"error": error, "message": message}, status_code=status, headers=headers)


def unauthorized() -> JSONResponse:
    # The same answer for no key, a malformed key, an unknown key and a revoked key.
    header = {"WWW-Authenticate": "Bearer"}
    return problem(401, "unauthorized", "A valid API key is required.", **header)
