from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from yatendi.domain.identity import Principal
from yatendi.domain.knowledge import Chunk
from yatendi.domain.retrieval import Candidate, Lane, SearchQuery


@dataclass(frozen=True, slots=True)
class CandidateRequest:
    query: SearchQuery
    embedding_model: str
    embedding: Sequence[float] | None
    """None when the vector lane is off or the embedder failed."""
    references: Sequence[str]
    """Item numbers the query names explicitly."""
    lanes: frozenset[Lane]
    pool: int
    """How many candidates each lane contributes before fusion."""


class SearchIndex(Protocol):
    async def candidates(self, principal: Principal, request: CandidateRequest) -> list[Candidate]:
        """Candidates from the enabled lanes, filtered and fused, best first."""
        ...


class IndexWriter(Protocol):
    async def product_hashes(self, principal: Principal, model: str) -> dict[UUID, str]:
        """Content hash of every product document already indexed with `model`."""
        ...

    async def put_products(
        self,
        principal: Principal,
        model: str,
        documents: Mapping[UUID, tuple[Chunk, Sequence[float]]],
        keep: Sequence[UUID],
    ) -> None:
        """Upsert the given documents and drop those of products not in `keep`."""
        ...

    async def put_source(
        self,
        principal: Principal,
        model: str,
        source_id: UUID,
        chunks: Sequence[tuple[Chunk, Sequence[float]]],
    ) -> None:
        """Replace the chunks of one source."""
        ...
