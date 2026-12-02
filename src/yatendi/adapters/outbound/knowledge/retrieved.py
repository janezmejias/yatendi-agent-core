from __future__ import annotations

from yatendi.application.retrieval.pipeline import Retriever
from yatendi.domain.identity import Principal
from yatendi.domain.retrieval import Candidate, DocKind, SearchQuery


class RetrievedKnowledge:
    """Only the passages that match the question.

    What this repository adds to the production design: the adapter to switch
    to when a business's documents no longer fit in the prompt. With no
    question there is nothing to retrieve, so nothing is put in the prompt up
    front; the model asks through the `search_policies` tool.
    """

    def __init__(self, retriever: Retriever) -> None:
        self._retriever = retriever

    async def lookup(
        self, principal: Principal, question: str | None, limit: int
    ) -> list[Candidate]:
        if not question:
            return []
        query = SearchQuery(question, DocKind.KNOWLEDGE, limit=limit)
        return list((await self._retriever.search(principal, query)).passages)
