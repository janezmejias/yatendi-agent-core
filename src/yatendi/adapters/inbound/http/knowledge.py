"""Loading the business's knowledge: text, a web page or a file.

Each request stores the source and returns at once with status `processing`.
A worker extracts, chunks, embeds and indexes it afterwards.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Body, UploadFile
from pydantic import BaseModel, Field, HttpUrl

from yatendi.adapters.inbound.http.deps import Caller, Deps
from yatendi.adapters.inbound.http.errors import Problem
from yatendi.application.ingestion.service import MAX_SOURCE_BYTES, SourceTooLarge
from yatendi.domain.knowledge import Source, SourceKind, SourceStatus

router = APIRouter(prefix="/v1/knowledge", tags=["knowledge"])


class TextSource(BaseModel):
    kind: Literal["text"]
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=MAX_SOURCE_BYTES)


class WebsiteSource(BaseModel):
    kind: Literal["website"]
    url: HttpUrl


class SourceView(BaseModel):
    id: UUID
    kind: SourceKind
    slug: str
    title: str
    uri: str | None
    status: SourceStatus
    error: str | None


def _view(source: Source) -> SourceView:
    return SourceView(
        id=source.id,
        kind=source.kind,
        slug=source.slug,
        title=source.title,
        uri=source.uri,
        status=source.status,
        error=source.error,
    )


_FAILURES: dict[int | str, dict[str, Any]] = {
    status: {"model": Problem} for status in (401, 403, 413, 422)
}


@router.post("/sources", status_code=202, summary="Add text or a web page", responses=_FAILURES)
async def add_source(
    body: Annotated[TextSource | WebsiteSource, Body(discriminator="kind")],
    deps: Deps,
    caller: Caller,
) -> SourceView:
    if isinstance(body, TextSource):
        return _view(await deps.ingestion.add_text(caller, body.title, body.text))
    return _view(await deps.ingestion.add_website(caller, str(body.url)))


@router.post("/files", status_code=202, summary="Upload a file", responses=_FAILURES)
async def add_file(file: UploadFile, deps: Deps, caller: Caller) -> SourceView:
    # Read one byte past the limit: enough to know it is too large, never more.
    data = await file.read(MAX_SOURCE_BYTES + 1)
    if len(data) > MAX_SOURCE_BYTES:
        raise SourceTooLarge(f"a source may be at most {MAX_SOURCE_BYTES // 1024 // 1024} MB")
    source = await deps.ingestion.add_file(
        caller, file.filename or "upload", file.content_type, data
    )
    return _view(source)


@router.get("/sources", summary="List sources and their status", responses=_FAILURES)
async def list_sources(deps: Deps, caller: Caller) -> list[SourceView]:
    return [_view(source) for source in await deps.ingestion.sources(caller)]
