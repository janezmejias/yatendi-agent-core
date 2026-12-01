"""The HTTP application: one FastAPI app that carries all three doors.

Chat, MCP and A2A are mounted here, and each one is a thin translation from its
protocol to the same use cases. Nothing in this package decides anything about
the business.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Response, status


def create_app(*, ready: Callable[[], Awaitable[bool]]) -> FastAPI:
    app = FastAPI(
        title="Yatendi agent core",
        version="0.1.0",
        summary="Catalog and account assistant for a wholesale business.",
    )

    @app.get("/healthz", tags=["ops"], summary="Liveness: the process is up")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", tags=["ops"], summary="Readiness: the database answers")
    async def readyz(response: Response) -> dict[str, str]:
        if await ready():
            return {"status": "ready"}
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "unavailable"}

    return app
