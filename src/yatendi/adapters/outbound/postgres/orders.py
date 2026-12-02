from __future__ import annotations

from decimal import Decimal
from typing import Any

from psycopg.types.json import Jsonb

from yatendi.adapters.outbound.postgres.database import Database
from yatendi.application.ports.audit_log import AuditEntry
from yatendi.application.ports.orders_repo import StoredDraft
from yatendi.domain.identity import Principal
from yatendi.domain.orders import Account, DraftOrder, Invoice, Order, OrderLine, OrderStatus

# The WHERE clause names tenant and account explicitly. Row-level security would
# filter the same rows without it; the explicit filter is the design, and the
# policy is what makes forgetting it harmless.
_ORDERS = """
SELECT o.order_number, o.status, o.placed_at, o.promised_ship_on, o.shipped_on,
       o.delivered_on, o.carrier, o.tracking_number, o.subtotal, o.shipping_cost, o.total,
       o.request_hash,
       (SELECT coalesce(jsonb_agg(jsonb_build_object(
                   'sku', l.sku, 'item_number', l.item_number, 'product_name', l.product_name,
                   'cases', l.cases, 'case_price', l.case_price::text,
                   'line_total', l.line_total::text)
                 ORDER BY l.line_no), '[]'::jsonb)
          FROM order_lines l WHERE l.order_id = o.id) AS lines
FROM orders o
WHERE o.tenant_id = %(tenant)s
  AND o.account_id = %(account)s
  AND (%(number)s::text IS NULL OR o.order_number = %(number)s)
  AND (%(key)s::text IS NULL OR o.idempotency_key = %(key)s)
ORDER BY o.placed_at DESC, o.order_number DESC
LIMIT %(limit)s
"""

_OPEN_INVOICES = """
SELECT i.invoice_number, o.order_number, i.issued_on, i.due_on, i.amount, i.amount_paid
FROM invoices i JOIN orders o ON o.id = i.order_id
WHERE i.tenant_id = %(tenant)s AND i.account_id = %(account)s AND i.amount_paid < i.amount
ORDER BY i.due_on, i.invoice_number
"""

_ACCOUNT = """
SELECT account_number, name, city, state, postal_code, payment_terms
FROM accounts
WHERE tenant_id = %(tenant)s AND id = %(account)s
"""

_INSERT_ORDER = """
INSERT INTO orders (tenant_id, account_id, status, subtotal, total, idempotency_key, request_hash)
VALUES (%(tenant)s, %(account)s, 'draft', %(subtotal)s, %(subtotal)s, %(key)s, %(hash)s)
ON CONFLICT (account_id, idempotency_key) DO NOTHING
RETURNING id, order_number
"""

_INSERT_LINE = """
INSERT INTO order_lines (order_id, tenant_id, account_id, line_no, sku, item_number,
                         product_name, cases, case_price, line_total)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""

_INSERT_AUDIT = """
INSERT INTO audit_log (tenant_id, account_id, actor_kind, subject, tool, arguments,
                       outcome, detail, duration_ms)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


class PostgresOrders:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def account(self, principal: Principal) -> Account | None:
        async with self._db.transaction(principal) as conn:
            row = await (await conn.execute(_ACCOUNT, _ids(principal))).fetchone()
        return Account(**row) if row else None

    async def by_number(self, principal: Principal, order_number: str) -> Order | None:
        rows = await self._orders(principal, number=order_number, limit=1)
        return _order(rows[0]) if rows else None

    async def recent(self, principal: Principal, limit: int) -> list[Order]:
        return [_order(row) for row in await self._orders(principal, limit=limit)]

    async def open_invoices(self, principal: Principal) -> list[Invoice]:
        async with self._db.transaction(principal) as conn:
            rows = await (await conn.execute(_OPEN_INVOICES, _ids(principal))).fetchall()
        return [Invoice(**row) for row in rows]

    async def by_idempotency_key(self, principal: Principal, key: str) -> StoredDraft | None:
        rows = await self._orders(principal, key=key, limit=1)
        return StoredDraft(_order(rows[0]), rows[0]["request_hash"]) if rows else None

    async def create_draft(
        self, principal: Principal, draft: DraftOrder, *, idempotency_key: str, request_hash: str
    ) -> Order | None:
        params = {
            **_ids(principal),
            "subtotal": draft.subtotal,
            "key": idempotency_key,
            "hash": request_hash,
        }
        # One transaction: the order and its lines exist together or not at all.
        async with self._db.transaction(principal) as conn:
            created = await (await conn.execute(_INSERT_ORDER, params)).fetchone()
            if created is None:
                return None
            async with conn.cursor() as cursor:
                await cursor.executemany(
                    _INSERT_LINE,
                    [
                        (
                            created["id"],
                            principal.tenant_id,
                            principal.account_id,
                            line_no,
                            line.sku,
                            line.item_number,
                            line.product_name,
                            line.cases,
                            line.case_price,
                            line.line_total,
                        )
                        for line_no, line in enumerate(draft.lines, start=1)
                    ],
                )
        return await self.by_number(principal, created["order_number"])

    async def _orders(
        self, principal: Principal, *, number: str | None = None, key: str | None = None, limit: int
    ) -> list[dict[str, Any]]:
        if principal.account_id is None:
            return []
        params = {**_ids(principal), "number": number, "key": key, "limit": limit}
        async with self._db.transaction(principal) as conn:
            return await (await conn.execute(_ORDERS, params)).fetchall()


class PostgresAuditLog:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def record(self, principal: Principal, entry: AuditEntry) -> None:
        async with self._db.transaction(principal) as conn:
            await conn.execute(
                _INSERT_AUDIT,
                (
                    principal.tenant_id,
                    principal.account_id,
                    principal.kind.value,
                    principal.subject,
                    entry.tool,
                    Jsonb(dict(entry.arguments)),
                    entry.outcome,
                    entry.detail,
                    entry.duration_ms,
                ),
            )


def _ids(principal: Principal) -> dict[str, Any]:
    return {"tenant": principal.tenant_id, "account": principal.account_id}


def _order(row: dict[str, Any]) -> Order:
    return Order(
        order_number=row["order_number"],
        status=OrderStatus(row["status"]),
        placed_at=row["placed_at"],
        promised_ship_on=row["promised_ship_on"],
        shipped_on=row["shipped_on"],
        delivered_on=row["delivered_on"],
        carrier=row["carrier"],
        tracking_number=row["tracking_number"],
        subtotal=row["subtotal"],
        shipping_cost=row["shipping_cost"],
        total=row["total"],
        lines=tuple(
            OrderLine(
                sku=line["sku"],
                item_number=line["item_number"],
                product_name=line["product_name"],
                cases=line["cases"],
                case_price=Decimal(line["case_price"]),
                line_total=Decimal(line["line_total"]),
            )
            for line in row["lines"]
        ),
    )
