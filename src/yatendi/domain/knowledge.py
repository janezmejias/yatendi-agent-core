"""What gets indexed: knowledge sources, and one document per product.

Two rules live here because they are decisions, not plumbing:

* A product becomes **one** search document, whatever its number of variants.
* That document says what the product is and what it is for. It does **not**
  say what it costs or how many are in stock. Those change by the hour, and a
  stale price inside an embedding is a wrong answer that looks right.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

from yatendi.domain.catalog import Product


class SourceKind(StrEnum):
    FILE = "file"
    WEBSITE = "website"
    TEXT = "text"


class SourceStatus(StrEnum):
    PROCESSING = "processing"
    ACTIVE = "active"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class Source:
    id: UUID
    kind: SourceKind
    slug: str
    title: str
    uri: str | None
    status: SourceStatus
    error: str | None


@dataclass(frozen=True, slots=True)
class Chunk:
    ordinal: int
    title: str
    content: str

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(f"{self.title}\n{self.content}".encode()).hexdigest()

    @property
    def text_to_embed(self) -> str:
        return f"{self.title}\n{self.content}"


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:60] or "source"


def product_document(product: Product) -> Chunk:
    """The search document of a product. No price, no stock: see the module docstring."""
    facts = []
    for key, value in product.attributes.items():
        if key == "family" or value is False:
            continue
        label = key.replace("_", " ")
        facts.append(label if value is True else f"{label} {value}")
    colors = [v.color for v in product.variants if v.color]
    sizes = [v.size for v in product.variants if v.size]
    parts = [
        product.description,
        f"Category: {product.category.replace('-', ' ')}.",
        f"Details: {', '.join(facts)}." if facts else "",
        f"Colors: {', '.join(colors)}." if colors else "",
        f"Sizes: {', '.join(sizes)}." if sizes else "",
        product.ordering_rules,
    ]
    return Chunk(
        ordinal=0,
        title=f"#{product.item_number} {product.name}",
        content=" ".join(part for part in parts if part),
    )


_HEADING = re.compile(r"^#{1,6}\s+(.*)$")


def chunk_document(title: str, text: str, *, max_chars: int = 1200) -> list[Chunk]:
    """Split a document into chunks that each make sense on their own.

    Markdown headings start a new chunk, and the heading travels with it in the
    title ("Returns > Damaged shipments"), so a chunk found by search still
    says what it is about. Within a section, paragraphs are packed up to
    `max_chars`; a paragraph is never cut in the middle.
    """
    sections: list[tuple[str, list[str]]] = [(title, [])]
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.strip().splitlines()
        heading = _HEADING.match(lines[0]) if lines else None
        if heading:
            name = heading.group(1).strip()
            sections.append((name if name == title else f"{title} > {name}", []))
            block = "\n".join(lines[1:]).strip()
        if block:
            sections[-1][1].append(" ".join(block.split()))

    chunks: list[Chunk] = []
    for section_title, paragraphs in sections:
        packed = ""
        for paragraph in paragraphs:
            if packed and len(packed) + len(paragraph) + 1 > max_chars:
                chunks.append(Chunk(len(chunks), section_title, packed))
                packed = ""
            packed = f"{packed} {paragraph}".strip()
        if packed:
            chunks.append(Chunk(len(chunks), section_title, packed))
    return chunks
