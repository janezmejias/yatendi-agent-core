from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class Reranker(Protocol):
    model: str

    async def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """One relevance score per passage, in the order given. Higher is better."""
        ...
