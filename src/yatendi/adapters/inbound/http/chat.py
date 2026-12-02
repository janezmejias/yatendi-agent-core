"""The chat door: a conversation is opened, then turns are posted to it.

Nothing here decides anything. A request is authenticated, its body is checked
against the contract, and the turn use case does the rest.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Header
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from yatendi.adapters.inbound.http.deps import Caller, Deps
from yatendi.adapters.inbound.http.errors import Problem, problem_for
from yatendi.application.agent.turn import MAX_MESSAGE_CHARS, TurnResult

router = APIRouter(prefix="/v1", tags=["chat"])


class Conversation(BaseModel):
    conversation_id: UUID


class TurnRequest(BaseModel):
    message: str = Field(
        min_length=1, max_length=MAX_MESSAGE_CHARS, description="What the customer wrote."
    )


IdempotencyKey = Annotated[
    str,
    Header(
        min_length=8,
        max_length=200,
        description=(
            "Chosen by the client, one per message. Sending the same key again returns the "
            "stored answer instead of running the turn, and its tools, a second time."
        ),
    ),
]

_FAILURES: dict[int | str, dict[str, Any]] = {
    status: {"model": Problem} for status in (401, 403, 404, 409, 422, 503, 504)
}


@router.post("/conversations", status_code=201, summary="Start a conversation", responses=_FAILURES)
async def open_conversation(deps: Deps, caller: Caller) -> Conversation:
    return Conversation(conversation_id=await deps.agent.open_conversation(caller))


@router.post(
    "/conversations/{conversation_id}/turns",
    summary="Send a message and get the answer",
    responses=_FAILURES,
)
async def take_turn(
    conversation_id: UUID,
    body: TurnRequest,
    idempotency_key: IdempotencyKey,
    deps: Deps,
    caller: Caller,
) -> TurnResult:
    return await deps.agent.turn(
        caller, conversation_id, body.message, idempotency_key=idempotency_key
    )


@router.post(
    "/conversations/{conversation_id}/turns/stream",
    summary="Send a message and get the answer as server-sent events",
    response_class=StreamingResponse,
    responses={
        **_FAILURES,
        200: {
            "content": {"text/event-stream": {}},
            "description": (
                "`text` events carry what the model writes as it writes it, which can include "
                "a line written before it looks something up. `done` carries the same body as "
                "the non-streaming endpoint, and its `reply` is the answer. `error` ends a "
                "stream that failed."
            ),
        },
    },
)
async def stream_turn(
    conversation_id: UUID,
    body: TurnRequest,
    idempotency_key: IdempotencyKey,
    deps: Deps,
    caller: Caller,
) -> Response:
    events: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()

    async def on_text(delta: str) -> None:
        await events.put(("text", {"delta": delta}))

    async def run() -> None:
        try:
            result = await deps.agent.turn(
                caller,
                conversation_id,
                body.message,
                idempotency_key=idempotency_key,
                on_text=on_text,
            )
        except Exception as error:
            status, problem, _ = problem_for(error)
            await events.put(("error", {"status": status, **problem.model_dump()}))
        else:
            await events.put(("done", result.model_dump(mode="json")))

    turn = asyncio.create_task(run())
    try:
        first = await events.get()
    except BaseException:
        turn.cancel()
        raise
    if first[0] == "error":
        # Nothing has been sent yet, so a failure can still be a real status code.
        await turn
        status = first[1].pop("status")
        return JSONResponse(first[1], status_code=status)

    async def stream() -> AsyncIterator[str]:
        try:
            event = first
            while True:
                yield f"event: {event[0]}\ndata: {json.dumps(event[1])}\n\n"
                if event[0] != "text":
                    return
                event = await events.get()
        finally:
            turn.cancel()  # the client went away: stop the turn, which releases the conversation

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
