from __future__ import annotations

from typing import Protocol

from yatendi.domain.identity import Principal
from yatendi.domain.retrieval import Candidate


class KnowledgeStore(Protocol):
    """What the business has written down, as the model should see it.

    Two adapters implement this, and the difference between them is the design
    decision this repository is about:

    * `PromptKnowledge` returns everything, every time. While a business's
      knowledge fits in the context window this is the right answer: nothing to
      index, nothing to tune, nothing to get wrong. It is what Yatendi runs in
      production.
    * `RetrievedKnowledge` returns the few passages that match the question. It
      is what you switch to when "everything" stops fitting.
    """

    async def lookup(
        self, principal: Principal, question: str | None, limit: int
    ) -> list[Candidate]:
        """Passages for `question`. With no question: whatever belongs in every prompt."""
        ...
