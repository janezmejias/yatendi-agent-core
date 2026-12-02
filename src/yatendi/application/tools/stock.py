"""Stock, price breaks and ordering rules of one item, read at the moment of asking.

Search finds *which* item. This tool, and the search tool's own hydration step,
answer *how much* and *how many*, always from the transactional tables. A price
or a stock level is never read out of the search index.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field

from yatendi.application.ports.catalog_repo import CatalogRepository
from yatendi.application.tools.registry import Tool, ToolFailure, ToolInput
from yatendi.domain.catalog import Product, item_number_of
from yatendi.domain.identity import Principal, Scope


class CheckStockInput(ToolInput):
    item: str = Field(
        min_length=4,
        max_length=16,
        description="An item number such as #4127, or one of its SKUs such as 4127-WH.",
    )


class VariantStock(BaseModel):
    sku: str
    color: str | None = None
    size: str | None = None
    cases_in_stock: int
    restock_on: date | None = None


class PriceBreakView(BaseModel):
    min_cases: int
    case_price: Decimal
    unit_price: Decimal


class ItemStock(BaseModel):
    ref: str = Field(description="Cite this when you mention the item, e.g. [item:4127].")
    item_number: str
    name: str
    units_per_case: int
    min_order_cases: int
    order_multiple_cases: int
    lead_time_days: int
    ordering_rules: str
    price_breaks: list[PriceBreakView]
    variants: list[VariantStock]


def item_stock(product: Product) -> ItemStock:
    return ItemStock(
        ref=f"item:{product.item_number}",
        item_number=product.item_number,
        name=product.name,
        units_per_case=product.case_pack.units_per_case,
        min_order_cases=product.min_order_cases,
        order_multiple_cases=product.order_multiple_cases,
        lead_time_days=product.lead_time_days,
        ordering_rules=product.ordering_rules,
        price_breaks=[
            PriceBreakView(
                min_cases=b.min_cases,
                case_price=b.case_price,
                unit_price=product.unit_price(b.min_cases),
            )
            for b in product.price_breaks
        ],
        variants=[
            VariantStock(
                sku=v.sku,
                color=v.color,
                size=v.size,
                cases_in_stock=v.stock_cases,
                restock_on=v.restock_on,
            )
            for v in product.variants
        ],
    )


async def find_product(catalog: CatalogRepository, principal: Principal, item: str) -> Product:
    item_number = item_number_of(item)
    product = await catalog.by_item_number(principal, item_number) if item_number else None
    if product is None:
        raise ToolFailure("not_found", f"No item {item} in the catalog.")
    return product


def stock_tools(catalog: CatalogRepository) -> list[Tool[Any]]:
    async def check_stock(principal: Principal, args: CheckStockInput) -> ItemStock:
        return item_stock(await find_product(catalog, principal, args.item))

    return [
        Tool(
            name="check_stock",
            description=(
                "Current stock per variant, price breaks, minimum order and lead time of one "
                "catalog item, by item number or SKU. Use it for any question about price or "
                "availability of a known item: these figures change and must not be quoted "
                "from memory or from search results."
            ),
            input_model=CheckStockInput,
            output_model=ItemStock,
            scopes=frozenset({Scope.CATALOG_READ}),
            mutates=False,
            handler=check_stock,
        )
    ]
