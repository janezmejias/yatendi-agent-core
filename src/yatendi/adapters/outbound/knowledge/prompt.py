from __future__ import annotations

from yatendi.application.ports.sources_repo import SourceRepository
from yatendi.domain.identity import Principal
from yatendi.domain.retrieval import Candidate


class PromptKnowledge:
    """Everything the business wrote, whole, every time.

    This is the production design: when the knowledge of one small business
    fits in the context window, putting all of it in the prompt beats any
    retrieval system. Nothing can fail to be retrieved, and a cached prompt
    prefix makes it cheap.
    """

    def __init__(self, sources: SourceRepository) -> None:
        self._sources = sources

    async def lookup(
        self, principal: Principal, question: str | None, limit: int
    ) -> list[Candidate]:
        return [
            Candidate(
                chunk_id=0,
                ref=f"doc:{source.slug}",
                title=source.title,
                content=text,
                product_id=None,
                score=1.0,
                lanes=frozenset(),
            )
            for source, text in await self._sources.active_texts(principal)
        ]
