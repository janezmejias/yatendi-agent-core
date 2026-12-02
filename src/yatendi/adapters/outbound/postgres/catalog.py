from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from typing import Any
from uuid import UUID

from yatendi.adapters.outbound.postgres.database import Database
from yatendi.domain.catalog import CasePack, PriceBreak, Product, Variant
from yatendi.domain.identity import Principal
from yatendi.domain.shipping import ZoneRate

# One statement loads a product with its price breaks and variants, for any
# number of products. Prices travel as text so they stay exact decimals.
_PRODUCTS = """
SELECT p.id, p.item_number, p.name, p.category, p.description, p.attributes,
       p.ordering_rules, p.min_order_cases, p.order_multiple_cases, p.lead_time_days,
       p.units_per_case, p.case_weight_lb, p.case_length_in, p.case_width_in, p.case_height_in,
       (SELECT coalesce(jsonb_agg(jsonb_build_object(
                   'min_cases', b.min_cases, 'case_price', b.case_price::text)
                 ORDER BY b.min_cases), '[]'::jsonb)
          FROM price_breaks b WHERE b.product_id = p.id) AS price_breaks,
       (SELECT coalesce(jsonb_agg(jsonb_build_object(
                   'sku', v.sku, 'color', v.color, 'size', v.size,
                   'stock_cases', v.stock_cases, 'restock_on', v.restock_on)
                 ORDER BY v.sku), '[]'::jsonb)
          FROM variants v WHERE v.product_id = p.id) AS variants
FROM products p
WHERE p.tenant_id = %(tenant)s
  AND p.active
  AND (%(everything)s
       OR p.id = ANY(%(ids)s::uuid[])
       OR p.item_number = ANY(%(items)s::text[])
       OR EXISTS (SELECT 1 FROM variants v
                  WHERE v.product_id = p.id AND v.sku = ANY(%(skus)s::text[])))
"""

_RATE = """
SELECT zone, rate_per_lb, minimum_charge, handling_per_case, transit_days
FROM shipping_rates
WHERE tenant_id = %(tenant)s AND postal_prefix = left(%(postal_code)s, 1)
"""


class PostgresCatalog:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def by_ids(self, principal: Principal, ids: Sequence[UUID]) -> dict[UUID, Product]:
        return {p.id: p for p in await self._load(principal, ids=ids)}

    async def all(self, principal: Principal) -> list[Product]:
        return await self._load(principal, everything=True)

    async def categories(self, principal: Principal) -> list[str]:
        query = "SELECT DISTINCT category FROM products WHERE tenant_id = %s AND active ORDER BY 1"
        async with self._db.transaction(principal) as conn:
            rows = await (await conn.execute(query, (principal.tenant_id,))).fetchall()
        return [row["category"] for row in rows]

    async def by_item_number(self, principal: Principal, item_number: str) -> Product | None:
        found = await self._load(principal, items=[item_number])
        return found[0] if found else None

    async def by_skus(self, principal: Principal, skus: Sequence[str]) -> dict[str, Product]:
        wanted = set(skus)
        return {
            variant.sku: product
            for product in await self._load(principal, skus=skus)
            for variant in product.variants
            if variant.sku in wanted
        }

    async def shipping_rate(self, principal: Principal, postal_code: str) -> ZoneRate | None:
        async with self._db.transaction(principal) as conn:
            cursor = await conn.execute(
                _RATE, {"tenant": principal.tenant_id, "postal_code": postal_code}
            )
            row = await cursor.fetchone()
        return ZoneRate(**row) if row else None

    async def _load(
        self,
        principal: Principal,
        *,
        ids: Sequence[UUID] = (),
        items: Sequence[str] = (),
        skus: Sequence[str] = (),
        everything: bool = False,
    ) -> list[Product]:
        if not (ids or items or skus or everything):
            return []
        params = {
            "tenant": principal.tenant_id,
            "everything": everything,
            "ids": list(ids),
            "items": list(items),
            "skus": list(skus),
        }
        async with self._db.transaction(principal) as conn:
            rows = await (await conn.execute(_PRODUCTS, params)).fetchall()
        return [_product(row) for row in rows]


def _product(row: dict[str, Any]) -> Product:
    return Product(
        id=row["id"],
        item_number=row["item_number"],
        name=row["name"],
        category=row["category"],
        description=row["description"],
        attributes=row["attributes"],
        ordering_rules=row["ordering_rules"],
        min_order_cases=row["min_order_cases"],
        order_multiple_cases=row["order_multiple_cases"],
        lead_time_days=row["lead_time_days"],
        case_pack=CasePack(
            units_per_case=row["units_per_case"],
            weight_lb=row["case_weight_lb"],
            length_in=row["case_length_in"],
            width_in=row["case_width_in"],
            height_in=row["case_height_in"],
        ),
        price_breaks=tuple(
            PriceBreak(b["min_cases"], Decimal(b["case_price"])) for b in row["price_breaks"]
        ),
        variants=tuple(
            Variant(
                sku=v["sku"],
                color=v["color"],
                size=v["size"],
                stock_cases=v["stock_cases"],
                restock_on=date.fromisoformat(v["restock_on"]) if v["restock_on"] else None,
            )
            for v in row["variants"]
        ),
    )
