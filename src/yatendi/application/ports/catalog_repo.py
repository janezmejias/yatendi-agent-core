from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol
from uuid import UUID

from yatendi.domain.catalog import Product
from yatendi.domain.identity import Principal
from yatendi.domain.shipping import ZoneRate


class CatalogRepository(Protocol):
    """The catalog as it is right now: prices and stock are never cached.

    Each lookup takes several keys and answers with one query, so pricing ten
    search results costs one round trip, not ten.
    """

    async def by_ids(self, principal: Principal, ids: Sequence[UUID]) -> dict[UUID, Product]: ...

    async def all(self, principal: Principal) -> list[Product]:
        """Every active product. For indexing, not for answering."""
        ...

    async def categories(self, principal: Principal) -> list[str]: ...

    async def by_item_number(self, principal: Principal, item_number: str) -> Product | None: ...

    async def by_skus(self, principal: Principal, skus: Sequence[str]) -> dict[str, Product]:
        """Map each SKU that exists to its product."""
        ...

    async def shipping_rate(self, principal: Principal, postal_code: str) -> ZoneRate | None: ...
