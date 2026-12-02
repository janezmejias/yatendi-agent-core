"""Write the invented businesses into the database.

Runs on the owner connection, like migrations: the application role is not
allowed to write the catalog, and that is the point of having two roles.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg
from psycopg.types.json import Jsonb

from seed.accounts import (
    JANITORIAL_ACCOUNTS,
    PACKAGING_ACCOUNTS,
    SeededAccount,
    build_accounts,
    rate_card,
)
from seed.catalog import JANITORIAL, NAMESPACE, PACKAGING, build_catalog
from yatendi.domain.catalog import Product
from yatendi.domain.identity import ActorKind, Principal, Scope

if TYPE_CHECKING:
    from yatendi.bootstrap.container import Services

POLICIES = Path(__file__).parent / "policies"

_PACKAGING_INSTRUCTIONS = (
    "You answer for Example Packaging Supply, a wholesaler of food-service packaging and "
    "disposables: cups, lids, takeout containers, bags, cutlery and napkins. Its customers "
    "are restaurants, cafes and caterers that buy by the case."
)
_JANITORIAL_INSTRUCTIONS = (
    "You answer for Sample Janitorial Co., a wholesaler of cleaning and restroom supplies "
    "for offices and gyms."
)


@dataclass(frozen=True)
class SeededTenant:
    id: uuid.UUID
    agent_id: uuid.UUID
    slug: str
    name: str
    instructions: str
    products: list[Product]
    accounts: list[SeededAccount]

    def owner(self) -> Principal:
        """The business itself: may manage knowledge, has no customer account."""
        return Principal(
            tenant_id=self.id,
            agent_id=self.agent_id,
            account_id=None,
            scopes=frozenset({Scope.KNOWLEDGE_WRITE, Scope.KNOWLEDGE_READ, Scope.CATALOG_READ}),
            kind=ActorKind.WORKER,
            subject="seed",
        )


async def index(services: Services, tenants: list[SeededTenant]) -> int:
    """Submit each business's policy files and its catalog, then run the worker dry.

    This goes through the same ingestion service and the same queue as an
    upload over the API. The seed has no private way in.
    """
    for tenant in tenants:
        for path in sorted((POLICIES / tenant.slug).glob("*.md")):
            await services.ingestion.add_file(
                tenant.owner(), path.name, "text/markdown", path.read_bytes()
            )
        await services.ingestion.index_catalog(tenant.owner())
    return await services.worker.run_until_idle()


def build(today: date) -> list[SeededTenant]:
    tenants = []
    for slug, name, instructions, families, account_rows, seed in (
        ("example-packaging", "Example Packaging Supply", _PACKAGING_INSTRUCTIONS, PACKAGING, PACKAGING_ACCOUNTS, 42),
        ("sample-janitorial", "Sample Janitorial Co.", _JANITORIAL_INSTRUCTIONS, JANITORIAL, JANITORIAL_ACCOUNTS, 43),
    ):  # fmt: skip
        products = build_catalog(slug, families, today, seed)
        tenants.append(
            SeededTenant(
                id=uuid.uuid5(NAMESPACE, f"{slug}/tenant"),
                agent_id=uuid.uuid5(NAMESPACE, f"{slug}/agent"),
                slug=slug,
                name=name,
                instructions=instructions,
                products=products,
                accounts=build_accounts(slug, account_rows, products, today, seed),
            )
        )
    return tenants


def load(conn: psycopg.Connection[Any], today: date) -> list[SeededTenant]:
    """Replace everything with a fresh copy of the demo data."""
    tenants = build(today)
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("TRUNCATE tenants CASCADE")
        for tenant in tenants:
            _load_tenant(cur, tenant)
    return tenants


def _load_tenant(cur: psycopg.Cursor[Any], tenant: SeededTenant) -> None:
    t = tenant.id
    cur.execute("INSERT INTO tenants (id, slug, name) VALUES (%s, %s, %s)", (t, tenant.slug, tenant.name))  # fmt: skip
    cur.execute(
        "INSERT INTO agents (id, tenant_id, name, instructions) VALUES (%s, %s, %s, %s)",
        (tenant.agent_id, t, "Customer assistant", tenant.instructions),
    )
    cur.executemany(
        "INSERT INTO shipping_rates VALUES (%s, %s, %s, %s, %s, %s, %s)",
        [
            (t, prefix, r.zone, r.rate_per_lb, r.minimum_charge, r.handling_per_case, r.transit_days)
            for prefix, r in rate_card().items()
        ],
    )  # fmt: skip
    cur.executemany(
        "INSERT INTO products (id, tenant_id, item_number, name, category, description,"
        " attributes, ordering_rules, min_order_cases, order_multiple_cases, lead_time_days,"
        " units_per_case, case_weight_lb, case_length_in, case_width_in, case_height_in)"
        " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
        [
            (
                p.id, t, p.item_number, p.name, p.category, p.description, Jsonb(dict(p.attributes)),
                p.ordering_rules, p.min_order_cases, p.order_multiple_cases, p.lead_time_days,
                p.case_pack.units_per_case, p.case_pack.weight_lb, p.case_pack.length_in,
                p.case_pack.width_in, p.case_pack.height_in,
            )
            for p in tenant.products
        ],
    )  # fmt: skip
    cur.executemany(
        "INSERT INTO variants (id, tenant_id, product_id, sku, color, size, stock_cases, restock_on)"
        " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
        [
            (uuid.uuid5(NAMESPACE, f"{tenant.slug}/sku/{v.sku}"), t, p.id, v.sku, v.color, v.size, v.stock_cases, v.restock_on)
            for p in tenant.products
            for v in p.variants
        ],
    )  # fmt: skip
    cur.executemany(
        "INSERT INTO price_breaks VALUES (%s, %s, %s, %s)",
        [(t, p.id, b.min_cases, b.case_price) for p in tenant.products for b in p.price_breaks],
    )
    for seeded in tenant.accounts:
        a = seeded.account
        cur.execute(
            "INSERT INTO accounts VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
            (seeded.id, t, a.account_number, a.name, a.city, a.state, a.postal_code, a.payment_terms),
        )  # fmt: skip
        order_ids = {}
        for o in seeded.orders:
            order_ids[o.order_number] = uuid.uuid5(NAMESPACE, f"{tenant.slug}/order/{o.order_number}")  # fmt: skip
            cur.execute(
                "INSERT INTO orders (id, tenant_id, account_id, order_number, status, placed_at,"
                " promised_ship_on, shipped_on, delivered_on, carrier, tracking_number, subtotal,"
                " shipping_cost, total) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    order_ids[o.order_number], t, seeded.id, o.order_number, o.status.value,
                    o.placed_at, o.promised_ship_on, o.shipped_on, o.delivered_on, o.carrier,
                    o.tracking_number, o.subtotal, o.shipping_cost, o.total,
                ),
            )  # fmt: skip
            cur.executemany(
                "INSERT INTO order_lines VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (order_ids[o.order_number], t, seeded.id, n, ln.sku, ln.item_number, ln.product_name, ln.cases, ln.case_price, ln.line_total)
                    for n, ln in enumerate(o.lines, start=1)
                ],
            )  # fmt: skip
        cur.executemany(
            "INSERT INTO invoices VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
            [
                (uuid.uuid5(NAMESPACE, f"{tenant.slug}/invoice/{i.invoice_number}"), t, seeded.id, order_ids[i.order_number], i.invoice_number, i.issued_on, i.due_on, i.amount, i.amount_paid)
                for i in seeded.invoices
            ],
        )  # fmt: skip
