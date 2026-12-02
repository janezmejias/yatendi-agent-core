"""Invented customers, with an order and invoice history that adds up.

Order totals are computed with the same domain code the application uses
(price breaks, dimensional-weight shipping), so what a tool reports about a
seeded order agrees with what it would compute for a new one.
"""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal

from seed.catalog import NAMESPACE
from yatendi.domain.catalog import Product
from yatendi.domain.orders import Account, Invoice, Order, OrderLine, OrderStatus
from yatendi.domain.shipping import ZoneRate, quote

#: (account number, name, city, state, ZIP, payment terms). None of these exist.
PACKAGING_ACCOUNTS = (
    ("AC-1001", "Moonlit Otter Coffee", "Portland", "OR", "97209", "Net 30"),
    ("AC-1002", "Third Paper Crane Bakery", "Oakland", "CA", "94607", "Net 30"),
    ("AC-1003", "Sideways Spoon Diner", "Austin", "TX", "78702", "Net 15"),
    ("AC-1004", "Lantern and Ladle Noodle Bar", "Seattle", "WA", "98104", "Net 30"),
    ("AC-1005", "Quiet Kelp Smoothies", "San Diego", "CA", "92101", "Prepaid"),
    ("AC-1006", "Copper Comet Coffee Cart", "Denver", "CO", "80205", "Net 15"),
    ("AC-1007", "Fig and Fennel Catering", "Chicago", "IL", "60607", "Net 30"),
    ("AC-1008", "Heron in Slippers Tea Room", "Atlanta", "GA", "30308", "Net 30"),
    ("AC-1009", "Pie in the Skylight", "Nashville", "TN", "37203", "Net 15"),
    ("AC-1010", "Tuesday Taco Observatory", "Phoenix", "AZ", "85004", "Prepaid"),
)
JANITORIAL_ACCOUNTS = (
    ("AC-1001", "Umbrella Street Offices", "Columbus", "OH", "43215", "Net 30"),
    ("AC-1002", "Gym of the Seven Stairs", "Tampa", "FL", "33602", "Net 15"),
)

_TERM_DAYS = {"Net 30": 30, "Net 15": 15, "Prepaid": 0}
_CARRIERS = ("Regional Ground", "LTL Freight")


@dataclass(frozen=True)
class SeededAccount:
    id: uuid.UUID
    account: Account
    orders: tuple[Order, ...]
    invoices: tuple[Invoice, ...]


def rate_card() -> dict[str, ZoneRate]:
    """Zone by first ZIP digit, as seen from a warehouse in the middle of the country."""
    zones = {"6": 2, "5": 3, "7": 3, "4": 4, "3": 5, "8": 5, "1": 6, "2": 6, "0": 7, "9": 7}
    return {
        prefix: ZoneRate(
            zone=zone,
            rate_per_lb=Decimal("0.38") + Decimal("0.07") * zone,
            minimum_charge=Decimal(14 + 2 * zone),
            handling_per_case=Decimal("1.25"),
            transit_days=max(1, zone - 1),
        )
        for prefix, zone in zones.items()
    }


def build_accounts(
    tenant_slug: str,
    rows: tuple[tuple[str, str, str, str, str, str], ...],
    catalog: list[Product],
    today: date,
    seed: int = 7,
) -> list[SeededAccount]:
    rng = random.Random(seed)
    rates = rate_card()
    counter = 100_000
    accounts: list[SeededAccount] = []
    for row in rows:
        account = Account(*row)
        orders: list[Order] = []
        invoices: list[Invoice] = []
        # Oldest first, so order numbers grow with time like real ones do.
        for age in sorted((rng.randint(0, 120) for _ in range(rng.randint(6, 12))), reverse=True):
            counter += rng.randint(1, 40)
            order = _order(f"SO-{counter}", account, catalog, rates, today, age, rng)
            orders.append(order)
            invoice = _invoice(order, account, today, rng)
            if invoice:
                invoices.append(invoice)
        accounts.append(
            SeededAccount(
                id=uuid.uuid5(NAMESPACE, f"{tenant_slug}/account/{account.account_number}"),
                account=account,
                orders=tuple(orders),
                invoices=tuple(invoices),
            )
        )
    return accounts


def _order(
    number: str,
    account: Account,
    catalog: list[Product],
    rates: dict[str, ZoneRate],
    today: date,
    age_days: int,
    rng: random.Random,
) -> Order:
    placed = today - timedelta(days=age_days)
    lines: list[OrderLine] = []
    shipping = Decimal(0)
    lead_time = 1
    for product in rng.sample(catalog, rng.randint(1, 4)):
        cases = product.min_order_cases + product.order_multiple_cases * rng.randint(0, 6)
        variant = rng.choice(product.variants)
        case_price = product.case_price(cases)
        lines.append(
            OrderLine(variant.sku, product.item_number, product.name, cases, case_price, case_price * cases)
        )  # fmt: skip
        shipping += quote(product.case_pack, cases, rates[account.postal_code[0]]).cost
        lead_time = max(lead_time, product.lead_time_days)

    rate = rates[account.postal_code[0]]
    promised = placed + timedelta(days=lead_time)
    shipped = promised if promised <= today else None
    delivered = shipped + timedelta(days=rate.transit_days) if shipped else None
    if delivered and delivered > today:
        delivered = None
    if age_days > 30 and rng.random() < 0.06:
        status, shipped, delivered = OrderStatus.CANCELLED, None, None
    elif delivered:
        status = OrderStatus.DELIVERED
    elif shipped:
        status = OrderStatus.SHIPPED
    else:
        status = OrderStatus.CONFIRMED

    subtotal = sum((line.line_total for line in lines), Decimal(0))
    return Order(
        order_number=number,
        status=status,
        placed_at=datetime.combine(placed, time(rng.randint(8, 17), rng.randint(0, 59)), UTC),
        promised_ship_on=promised,
        shipped_on=shipped,
        delivered_on=delivered,
        carrier=rng.choice(_CARRIERS) if shipped else None,
        tracking_number=f"DEMO{rng.randint(10**9, 10**10 - 1)}" if shipped else None,
        subtotal=subtotal,
        shipping_cost=shipping,
        total=subtotal + shipping,
        lines=tuple(lines),
    )


def _invoice(order: Order, account: Account, today: date, rng: random.Random) -> Invoice | None:
    """Invoiced on shipment. Older invoices are mostly paid; a few are late."""
    if order.shipped_on is None:
        return None
    due = order.shipped_on + timedelta(days=_TERM_DAYS[account.payment_terms])
    if account.payment_terms == "Prepaid":
        paid = order.total
    elif due < today:
        paid = order.total if rng.random() < 0.75 else Decimal(0)
    else:
        paid = order.total if rng.random() < 0.25 else Decimal(0)
    return Invoice(
        invoice_number=order.order_number.replace("SO-", "INV-"),
        order_number=order.order_number,
        issued_on=order.shipped_on,
        due_on=due,
        amount=order.total,
        amount_paid=paid,
    )
