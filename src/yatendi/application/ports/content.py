from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class Fetched:
    media_type: str
    data: bytes


class PageFetcher(Protocol):
    async def fetch(self, url: str) -> Fetched:
        """Download a public web page. Must refuse private and internal addresses."""
        ...


class TextExtractor(Protocol):
    def extract(self, data: bytes, *, media_type: str | None, filename: str | None) -> str:
        """Plain text of a file. Raises ValueError for a type it cannot read."""
        ...
