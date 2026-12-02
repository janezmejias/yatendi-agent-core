"""One error shape for the whole API, and the one table that maps failures to it."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from yatendi.adapters.inbound.http.deps import Unauthorized
from yatendi.application.agent.turn import MessageRejected
from yatendi.application.ingestion.service import SourceTooLarge
from yatendi.application.ports.chat_model import ModelUnavailable
from yatendi.application.ports.conversations import (
    ConversationNotFound,
    IdempotencyKeyReused,
    LeaseLost,
    TurnInProgress,
)
from yatendi.domain.identity import Forbidden

logger = logging.getLogger(__name__)


class Problem(BaseModel):
    error: str
    message: str


def problem_for(error: Exception) -> tuple[int, Problem, dict[str, str]]:
    """Status, body and headers for a failure. Unknown failures say nothing about themselves."""
    match error:
        case Unauthorized():
            message = "A valid bearer credential is required."
            return (
                401,
                Problem(error="unauthorized", message=message),
                {"WWW-Authenticate": "Bearer"},
            )
        case Forbidden():
            return 403, Problem(error="forbidden", message=str(error)), {}
        case ConversationNotFound():
            return 404, Problem(error="not_found", message="No such conversation."), {}
        case TurnInProgress() | LeaseLost():
            message = "Another turn of this conversation is in progress. Retry shortly."
            return 409, Problem(error="turn_in_progress", message=message), {"Retry-After": "2"}
        case IdempotencyKeyReused():
            message = "This Idempotency-Key was already used for a different message."
            return 422, Problem(error="idempotency_key_reused", message=message), {}
        case MessageRejected():
            return 422, Problem(error="invalid_message", message=str(error)), {}
        case SourceTooLarge():
            return 413, Problem(error="too_large", message=str(error)), {}
        case ModelUnavailable():
            message = "The language model is not available right now. Retry later."
            return 503, Problem(error="model_unavailable", message=message), {"Retry-After": "5"}
        case TimeoutError():
            return 504, Problem(error="timeout", message="The turn took too long."), {}
    logger.exception("unhandled error", exc_info=error)
    return 500, Problem(error="internal_error", message="Something went wrong."), {}


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(Exception)
    async def handle(_: Request, error: Exception) -> JSONResponse:
        status, problem, headers = problem_for(error)
        return JSONResponse(problem.model_dump(), status_code=status, headers=headers)

    for known in (
        Unauthorized,
        Forbidden,
        ConversationNotFound,
        TurnInProgress,
        LeaseLost,
        IdempotencyKeyReused,
        MessageRejected,
        SourceTooLarge,
        ModelUnavailable,
        TimeoutError,
    ):
        app.add_exception_handler(known, handle)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, error: RequestValidationError) -> JSONResponse:
        details = "; ".join(
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors()
        )
        problem = Problem(error="invalid_request", message=details)
        return JSONResponse(problem.model_dump(), status_code=422)
