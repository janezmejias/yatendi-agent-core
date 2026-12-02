"""A deterministic reranker for tests: scores a passage by the query words it contains."""

from __future__ import annotations

import re
from collections.abc import Sequence

_WORD = re.compile(r"[a-z0-9]+")


class OverlapReranker:
    model = "word-overlap"

    async def score(self, query: str, passages: Sequence[str]) -> list[float]:
        wanted = set(_WORD.findall(query.lower()))
        if not wanted:
            return [0.0] * len(passages)
        return [len(wanted & set(_WORD.findall(p.lower()))) / len(wanted) for p in passages]
