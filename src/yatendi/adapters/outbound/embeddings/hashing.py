"""A deterministic embedder for tests: no model, no download, no network.

It hashes words into a fixed number of buckets, so texts that share words get
similar vectors. That is enough to exercise the vector lane, the index and the
pipeline. It is not a language model, and the retrieval eval does not use it.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence

_WORD = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    def __init__(self, model: str = "hashing-384", dimensions: int = 384) -> None:
        self.model = model
        self._dimensions = dimensions

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self._dimensions
        for word in _WORD.findall(text.lower()):
            stem = word[:-1] if len(word) > 3 and word.endswith("s") else word
            digest = hashlib.blake2b(f"{self.model}:{stem}".encode(), digest_size=8).digest()
            bucket = int.from_bytes(digest, "big")
            vector[bucket % self._dimensions] += 1.0 if bucket >> 63 else -1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]
