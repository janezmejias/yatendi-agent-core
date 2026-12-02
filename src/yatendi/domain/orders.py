"""Accounts, their orders and invoices, and the rules for placing an order.

`build_draft` is the guardrail for the one action in this system that changes
something. It takes what was asked for and the catalog as it is right now, and
either prices the order or says exactly why it cannot be placed. The price is
computed here from the price breaks. Nothing the caller says about price,
stock or totals is used, because the caller may be a language model.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum

from yatendi.domain.catalog import Product, quantity_problem


@dataclass(frozen=True, slots=True)
class Account:
    account_number: str
    name: str
    city: str
    state: str
    postal_code: str
    payment_terms: str


class OrderStatus(StrEnum):
    DRAFT = "draft"  # placed through the agent; not committed until the customer confirms
    CONFIRMED = "confirmed"
    SHIPPED = "shipped"
    DELIVERED = "delivered"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class OrderLine:
    sku: str
    item_number: str
    product_name: str
    cases: int
    case_price: Decimal
    line_total: Decimal


@dataclass(frozen=True, slots=True)
class Order:
    order_number: str
    status: OrderStatus
    placed_at: datetime
    promised_ship_on: date | None
    shipped_on: date | None
    delivered_on: date | None
    carrier: str | None
    tracking_number: str | None
    subtotal: Decimal
    shipping_cost: Decimal
    total: Decimal
    lines: tuple[OrderLine, ...]


@dataclass(frozen=True, slots=True)
class Invoice:
    invoice_number: str
    order_number: str
    issued_on: date
    due_on: date
    amount: Decimal
    amount_paid: Decimal

    @property
    def balance(self) -> Decimal:
        return self.amount - self.amount_paid

    def days_overdue(self, today: date) -> int:
        """Days past due while a balance remains; 0 if paid or not yet due."""
        if self.balance <= 0:
            return 0
        return max(0, (today - self.due_on).days)


_ORDER_DIGITS = re.compile(r"\d{4,}")


def normalize_order_number(text: str) -> str | None:
    """`so 104512`, `#104512` and `SO-104512` all mean SO-104512."""
    match = _ORDER_DIGITS.search(text)
    return f"SO-{match.group()}" if match else None


# --- placing an order ---------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RequestedLine:
    sku: str
    cases: int


@dataclass(frozen=True, slots=True)
class DraftOrder:
    lines: tuple[OrderLine, ...]
    subtotal: Decimal


@dataclass(frozen=True, slots=True)
class OrderRejected:
    """The order cannot be placed. `problems` lists every reason, not just the first."""

    problems: tuple[str, ...]


def build_draft(
    requested: Sequence[RequestedLine], catalog: Mapping[str, Product]
) -> DraftOrder | OrderRejected:
    """Validate and price an order against the catalog as it is now.

    `catalog` maps each requested SKU to its product. A SKU missing from the
    mapping does not exist for this business.

    Minimums, multiples and price breaks apply to a product's total across its
    variants: three cases of white plus two of black is five cases of that
    product, and is priced at the five-case break.
    """
    problems: list[str] = []
    if not requested:
        return OrderRejected(("An order needs at least one line.",))

    cases_by_sku: dict[str, int] = defaultdict(int)
    for line in requested:
        if line.cases <= 0:
            problems.append(f"{line.sku}: the quantity must be at least one case.")
        cases_by_sku[line.sku] += line.cases

    cases_by_product: dict[str, int] = defaultdict(int)
    for sku, cases in cases_by_sku.items():
        product = catalog.get(sku)
        if product is None:
            problems.append(f"{sku} is not a SKU in the catalog.")
            continue
        cases_by_product[product.item_number] += cases
        variant = product.variant(sku)
        if variant is not None and cases > variant.stock_cases:
            restock = f"; more expected on {variant.restock_on}" if variant.restock_on else ""
            problems.append(
                f"{sku}: {cases} cases requested, {variant.stock_cases} in stock{restock}."
            )

    products = {p.item_number: p for p in catalog.values()}
    for item_number, cases in cases_by_product.items():
        problem = quantity_problem(products[item_number], cases)
        if problem:
            problems.append(problem)

    if problems:
        return OrderRejected(tuple(problems))

    lines: list[OrderLine] = []
    for sku, cases in cases_by_sku.items():
        product = catalog[sku]
        case_price = product.case_price(cases_by_product[product.item_number])
        lines.append(
            OrderLine(
                sku=sku,
                item_number=product.item_number,
                product_name=product.name,
                cases=cases,
                case_price=case_price,
                line_total=case_price * cases,
            )
        )
    return DraftOrder(lines=tuple(lines), subtotal=sum((ln.line_total for ln in lines), Decimal(0)))
