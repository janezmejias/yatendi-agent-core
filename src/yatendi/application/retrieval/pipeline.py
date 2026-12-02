"""Retrieval as explicit stages, each with its own span in the trace.

    understand -> embed -> candidates (one SQL round trip) -> rerank -> assemble

Each stage can be switched off, which is how the eval measures what each one
contributes, and each stage that fails degrades instead of failing the answer:
without the embedder the exact and lexical lanes still run; without the
reranker the fused order is used. A degradation is always recorded. A worse
answer is acceptable; a worse answer nobody can see is not.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

from yatendi.application.ports.embedder import Embedder
from yatendi.application.ports.reranker import Reranker
from yatendi.application.ports.search_index import CandidateRequest, SearchIndex
from yatendi.application.tracing import span
from yatendi.domain.identity import Principal
from yatendi.domain.retrieval import (
    ALL_LANES,
    Candidate,
    DocKind,
    Lane,
    SearchQuery,
    item_references,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    lanes: frozenset[Lane] = ALL_LANES
    rerank: bool = True
    pool: int = 30
    """Candidates each lane contributes before fusion."""
    rerank_top: int = 20
    """How many fused candidates the reranker reads. Its cost is linear in this."""
    token_budget: int = 2000
    """Upper bound on what one search may add to the model's context."""


@dataclass(frozen=True, slots=True)
class Retrieved:
    passages: tuple[Candidate, ...]
    degraded: tuple[str, ...] = field(default=())


class Retriever:
    def __init__(
        self,
        index: SearchIndex,
        embedder: Embedder,
        reranker: Reranker | None = None,
        config: RetrievalConfig | None = None,
    ) -> None:
        self._index = index
        self._embedder = embedder
        self._reranker = reranker
        self._config = config or RetrievalConfig()

    async def search(
        self, principal: Principal, query: SearchQuery, config: RetrievalConfig | None = None
    ) -> Retrieved:
        config = config or self._config
        lanes = config.lanes
        degraded: list[str] = []

        # 1. Understand the query with what is cheap and deterministic: an item
        #    number is found by a regular expression, not by a model.
        with span("retrieve.understand") as attrs:
            wants_items = query.kind is DocKind.PRODUCT and Lane.EXACT in lanes
            references = item_references(query.text) if wants_items else ()
            attrs["references"] = list(references)

        # 2. Embed the query, unless the vector lane is off.
        embedding: list[float] | None = None
        if Lane.VECTOR in lanes:
            with span("retrieve.embed", model=self._embedder.model) as attrs:
                try:
                    embedding = await self._embedder.embed_query(query.text)
                except Exception:
                    logger.exception("embedding the query failed; continuing without vectors")
                    lanes = lanes - {Lane.VECTOR}
                    degraded.append("vector search unavailable; exact and keyword search only")
                    attrs["degraded"] = True

        # 3. Candidates from every lane, filtered and fused, in one round trip.
        with span("retrieve.candidates", lanes=sorted(lanes)) as attrs:
            candidates = await self._index.candidates(
                principal,
                CandidateRequest(
                    query=query,
                    embedding_model=self._embedder.model,
                    embedding=embedding,
                    references=references,
                    lanes=lanes,
                    pool=config.pool,
                ),
            )
            attrs["count"] = len(candidates)

        # 4. Rerank the head of the list.
        if config.rerank and self._reranker is not None and len(candidates) > 1:
            with span("retrieve.rerank", model=self._reranker.model) as attrs:
                try:
                    candidates = await self._rerank(query.text, candidates, config.rerank_top)
                except Exception:
                    logger.exception("reranking failed; using the fused order")
                    degraded.append("reranker unavailable; results are in fused order")
                    attrs["degraded"] = True

        # 5. Assemble what the model will read.
        with span("retrieve.assemble") as attrs:
            passages = _assemble(candidates, query.limit, config.token_budget)
            attrs["passages"] = len(passages)
        return Retrieved(tuple(passages), tuple(degraded))

    async def _rerank(self, text: str, candidates: list[Candidate], top: int) -> list[Candidate]:
        assert self._reranker is not None  # noqa: S101 - narrowed by the caller
        # A candidate found by its item number is pinned. "#4127" is a
        # statement of which item is meant, not a relevance question, and a
        # cross-encoder has no way to know that 4128 was a typo for it.
        pinned = [c for c in candidates if Lane.EXACT in c.lanes]
        rest = [c for c in candidates if Lane.EXACT not in c.lanes]
        head, tail = rest[:top], rest[top:]
        if len(head) < 2:
            return candidates
        scores = await self._reranker.score(text, [f"{c.title}\n{c.content}" for c in head])
        ranked = sorted(zip(scores, head, strict=True), key=lambda pair: pair[0], reverse=True)
        return [*pinned, *(replace(c, score=float(s)) for s, c in ranked), *tail]


def _assemble(candidates: list[Candidate], limit: int, token_budget: int) -> list[Candidate]:
    """Drop repeated text, stop at the limit or the token budget, keep the order."""
    passages: list[Candidate] = []
    seen: set[str] = set()
    spent = 0
    for candidate in candidates:
        fingerprint = " ".join(candidate.content.lower().split())
        if fingerprint in seen:
            continue
        cost = (len(candidate.title) + len(candidate.content)) // 4  # ~4 characters per token
        if passages and spent + cost > token_budget:
            break
        seen.add(fingerprint)
        passages.append(candidate)
        spent += cost
        if len(passages) == limit:
            break
    return passages
