"""The vocabulary of search: what is asked, what comes back, and item references."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from uuid import UUID


class DocKind(StrEnum):
    PRODUCT = "product"  # one document per catalog product
    KNOWLEDGE = "knowledge"  # chunks of the business's policy documents


class Lane(StrEnum):
    """The three ways a candidate can be found. Each catches what the others miss."""

    EXACT = "exact"  # an item number, tolerating one mistyped character
    LEXICAL = "lexical"  # Postgres full-text search
    VECTOR = "vector"  # nearest neighbours by embedding


ALL_LANES: frozenset[Lane] = frozenset(Lane)


@dataclass(frozen=True, slots=True)
class Filters:
    """Structured constraints. They are applied in SQL, never 'retrieved'."""

    category: str | None = None
    max_unit_price: Decimal | None = None
    in_stock_only: bool = False


@dataclass(frozen=True, slots=True)
class SearchQuery:
    text: str
    kind: DocKind
    filters: Filters = field(default_factory=Filters)
    limit: int = 5


@dataclass(frozen=True, slots=True)
class Candidate:
    chunk_id: int
    ref: str
    """How an answer cites this passage: `item:4127` or `doc:returns#2`."""
    title: str
    content: str
    product_id: UUID | None
    score: float
    lanes: frozenset[Lane]


# A four-digit number is an item reference only when the text says so: "#4127",
# "item 4127", a SKU such as "4127-WH", or a message that is nothing but the
# number. "2000 cups" is a quantity, and treating it as an item would be worse
# than missing a reference the other two lanes can still find.
_REFERENCES = re.compile(
    r"#\s?(\d{4})\b"
    r"|\b(?:item|sku|product|part)\s*(?:number|no\.?|#)?\s*:?\s*#?(\d{4})\b"
    r"|\b(\d{4})-[A-Za-z0-9]{1,8}\b"
    r"|^\s*(\d{4})\s*$",
    re.IGNORECASE,
)


def item_references(text: str) -> tuple[str, ...]:
    """Item numbers the text explicitly refers to, in order, without repeats."""
    found = (
        next(group for group in match.groups() if group) for match in _REFERENCES.finditer(text)
    )
    return tuple(dict.fromkeys(found))
