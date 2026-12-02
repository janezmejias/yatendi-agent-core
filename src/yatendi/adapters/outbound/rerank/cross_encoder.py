"""A cross-encoder reranker that runs on the CPU (ONNX, via fastembed).

A cross-encoder reads the query and one passage together and scores the pair.
That is more accurate than comparing two independent embeddings and much
slower, which is why it only sees the head of the candidate list.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any


class CrossEncoderReranker:
    def __init__(self, model_name: str, cache_dir: Path) -> None:
        self.model = model_name
        self._cache_dir = cache_dir
        self._encoder: Any = None
        self._lock = threading.Lock()

    async def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        return await asyncio.to_thread(self._score, query, list(passages))

    def _score(self, query: str, passages: list[str]) -> list[float]:
        with self._lock:
            if self._encoder is None:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._encoder = TextCrossEncoder(self.model, cache_dir=str(self._cache_dir))
        return [float(score) for score in self._encoder.rerank(query, passages)]
