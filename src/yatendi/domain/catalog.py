"""What the business sells: products, their variants, and how they are priced.

A product is sold by the case. Its price depends on how many cases are ordered
(price breaks), it has a minimum order, and some products only ship in
multiples. Those rules appear twice on purpose: as prose on the product page,
which is what people read and what gets indexed for search, and as the columns
modelled here, which is what the code checks an order against.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from uuid import UUID

#: Unit prices are quoted to a hundredth of a cent, as wholesale price lists do.
_UNIT_PRICE_STEP = Decimal("0.0001")

#: An item number is four digits. A SKU is the item number plus a variant code.
_ITEM_OR_SKU = re.compile(r"^#?\s*(\d{4})(?:-[A-Za-z0-9]{1,8})?$")


def item_number_of(text: str) -> str | None:
    """`#4127`, `4127` and the SKU `4127-WH` all name item 4127."""
    match = _ITEM_OR_SKU.match(text.strip())
    return match.group(1) if match else None


@dataclass(frozen=True, slots=True)
class PriceBreak:
    min_cases: int
    case_price: Decimal


@dataclass(frozen=True, slots=True)
class CasePack:
    """How a case is packed. Shipping cost is computed from this."""

    units_per_case: int
    weight_lb: Decimal
    length_in: Decimal
    width_in: Decimal
    height_in: Decimal


@dataclass(frozen=True, slots=True)
class Variant:
    sku: str
    color: str | None
    size: str | None
    stock_cases: int
    restock_on: date | None


@dataclass(frozen=True, slots=True)
class Product:
    id: UUID
    item_number: str
    name: str
    category: str
    description: str
    attributes: Mapping[str, object]
    ordering_rules: str
    min_order_cases: int
    order_multiple_cases: int
    lead_time_days: int
    case_pack: CasePack
    price_breaks: tuple[PriceBreak, ...]
    variants: tuple[Variant, ...]

    def case_price(self, cases: int) -> Decimal:
        return case_price_for(self.price_breaks, cases)

    def unit_price(self, cases: int) -> Decimal:
        per_unit = self.case_price(cases) / self.case_pack.units_per_case
        return per_unit.quantize(_UNIT_PRICE_STEP, rounding=ROUND_HALF_UP)

    def variant(self, sku: str) -> Variant | None:
        return next((v for v in self.variants if v.sku == sku), None)

    @property
    def stock_cases(self) -> int:
        return sum(v.stock_cases for v in self.variants)


def case_price_for(breaks: Sequence[PriceBreak], cases: int) -> Decimal:
    """Price of one case when `cases` are ordered: the deepest break reached.

    Below the first break the first break's price applies. Whether that
    quantity can be ordered at all is a separate question (`quantity_problem`).
    """
    if not breaks:
        raise ValueError("a product needs at least one price break")
    ordered = sorted(breaks, key=lambda b: b.min_cases)
    reached = [b for b in ordered if b.min_cases <= cases]
    return (reached[-1] if reached else ordered[0]).case_price


def cases_needed(units: int, units_per_case: int) -> int:
    """Whole cases needed to cover `units`. Cases are never split."""
    if units <= 0:
        raise ValueError("units must be positive")
    return -(-units // units_per_case)


def quantity_problem(product: Product, cases: int) -> str | None:
    """Why `cases` of this product cannot be ordered, or None if it can.

    The message is written for the customer: it says what to change.
    """
    if cases < product.min_order_cases:
        return (
            f"The minimum order for #{product.item_number} is "
            f"{product.min_order_cases} cases; {cases} requested."
        )
    if cases % product.order_multiple_cases:
        return (
            f"#{product.item_number} is sold in multiples of "
            f"{product.order_multiple_cases} cases; {cases} requested."
        )
    return None
