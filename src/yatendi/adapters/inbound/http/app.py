"""The HTTP application: one FastAPI app that carries all three doors.

Chat, MCP and A2A are served from here, and each one is a thin translation from
its protocol to the same use cases. Nothing in this package decides anything
about the business.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI, Response, status
from starlette.routing import Route

from yatendi import __version__
from yatendi.adapters.inbound.a2a.server import A2A_PATH, A2aDoor
from yatendi.adapters.inbound.http import chat, knowledge
from yatendi.adapters.inbound.http.deps import Deps, HttpDeps
from yatendi.adapters.inbound.http.errors import install_error_handlers
from yatendi.adapters.inbound.mcp.server import McpDoor

ops = APIRouter(tags=["ops"])


@ops.get("/healthz", summary="Liveness: the process is up")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@ops.get("/readyz", summary="Readiness: the database answers")
async def readyz(deps: Deps, response: Response) -> dict[str, str]:
    if await deps.ready():
        return {"status": "ready"}
    response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"status": "unavailable"}


def create_app(deps: HttpDeps, *, mcp: McpDoor, a2a: A2aDoor) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async with mcp.running():
            yield

    app = FastAPI(
        title="Yatendi agent core",
        version=__version__,
        summary="Catalog and account assistant for a wholesale business.",
        description=(
            "Two more doors are served next to this API and take an API key as a bearer "
            "token: the MCP server at `/mcp` (Streamable HTTP) and the A2A endpoint at "
            f"`{A2A_PATH}` (JSON-RPC), whose agent card is at `/.well-known/agent-card.json`."
        ),
        lifespan=lifespan,
    )
    app.state.deps = deps
    app.include_router(ops)
    app.include_router(chat.router)
    app.include_router(knowledge.router)
    # Plain routes, not mounts: the endpoint is `/mcp` itself, with no redirect.
    app.router.routes.append(Route("/mcp", endpoint=mcp))
    app.router.routes.append(Route(A2A_PATH, endpoint=a2a))
    app.router.routes.extend(a2a.card_routes)
    install_error_handlers(app)
    return app
