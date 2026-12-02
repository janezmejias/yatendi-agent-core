"""Embeddings from an open model that runs on the CPU (ONNX, via fastembed).

Local on purpose: the demo and the retrieval eval run with no API key and send
no customer text to a third party. A hosted embedding API is another adapter
behind the same port.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any


class LocalEmbedder:
    def __init__(self, model_name: str, cache_dir: Path) -> None:
        self.model = model_name
        self._cache_dir = cache_dir
        self._encoder: Any = None
        self._lock = threading.Lock()

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        # Inference is CPU-bound: off the event loop, so requests keep flowing.
        return await asyncio.to_thread(self._embed_documents, list(texts))

    async def embed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._embed_query, text)

    def _load(self) -> Any:
        with self._lock:
            if self._encoder is None:
                from fastembed import TextEmbedding  # imported late: it is slow to import

                self._encoder = TextEmbedding(self.model, cache_dir=str(self._cache_dir))
            return self._encoder

    def _embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._load().embed(texts, batch_size=64)]

    def _embed_query(self, text: str) -> list[float]:
        vector: list[float] = next(iter(self._load().query_embed(text))).tolist()
        return vector
