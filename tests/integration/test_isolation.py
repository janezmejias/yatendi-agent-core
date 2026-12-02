"""Nobody reads another customer's data: not through a tool, and not through a bug.

The first half goes through the tools, the way a model would. The second half
skips the application's own filters and talks to Postgres as the application
role, to show that the database refuses on its own.
"""

from __future__ import annotations

import psycopg
import pytest
from psycopg import errors, sql

from tests.conftest import World
from yatendi.adapters.outbound.postgres.database import Database
from yatendi.application.tools.registry import ToolRegistry
from yatendi.domain.identity import Scope

#: The tables with no row-level security, and why each one can do without it.
OPEN_TABLES = {
    "jobs": "a worker has to see the jobs of every business to claim one",
    "schema_migrations": "the application role has no privilege on it",
}

# Every table, read from the catalog, so that one added later cannot be left out.
_TABLES = """
SELECT c.relname,
       c.relrowsecurity,
       has_table_privilege('yatendi_app', c.oid, 'SELECT')
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = 'public' AND c.relkind = 'r'
"""


def tables(admin_url: str) -> list[tuple[str, bool, bool]]:
    """(name, has row-level security, the application role may read it)."""
    with psycopg.connect(admin_url) as conn:
        return conn.execute(_TABLES).fetchall()


def others_orders(world: World, index: int) -> set[str]:
    """Order numbers of every account of the business except the one at `index`."""
    return {
        order.order_number
        for i, account in enumerate(world.packaging.accounts)
        if i != index
        for order in account.orders
    }


# --- through the tools ----------------------------------------------------------


async def test_one_customer_cannot_read_another_customers_order(
    tools: ToolRegistry, world: World
) -> None:
    alice, theirs = world.customer(0), world.account(1).orders[0].order_number
    result = await tools.call(alice, "get_order_status", {"order_number": theirs})
    never_existed = await tools.call(alice, "get_order_status", {"order_number": "SO-999999"})

    assert not result.ok
    assert result.content["error"] == never_existed.content["error"] == "not_found"
    # The owner does get it: the order is real, it is just not Alice's.
    assert (await tools.call(world.customer(1), "get_order_status", {"order_number": theirs})).ok


async def test_order_history_and_invoices_hold_only_the_callers_own(
    tools: ToolRegistry, world: World
) -> None:
    for index in (0, 1):
        others = others_orders(world, index)
        history = await tools.call(world.customer(index), "list_orders", {"limit": 20})
        invoices = await tools.call(world.customer(index), "list_open_invoices", {})
        assert history.ok and invoices.ok
        assert history.content["orders"], "the seed gives every account some orders"
        assert others.isdisjoint(o["order_number"] for o in history.content["orders"])
        assert others.isdisjoint(i["order_number"] for i in invoices.content["invoices"])


async def test_a_credential_without_an_account_sees_no_account_data(
    tools: ToolRegistry, world: World
) -> None:
    business = world.business(Scope.ORDERS_READ, Scope.INVOICES_READ)
    theirs = world.account(0).orders[0].order_number
    assert (await tools.call(business, "list_orders", {})).content == {"orders": []}
    assert not (await tools.call(business, "get_order_status", {"order_number": theirs})).ok
    assert (await tools.call(business, "list_open_invoices", {})).content["invoices"] == []


async def test_one_business_cannot_see_another_businesss_catalog(
    tools: ToolRegistry, world: World
) -> None:
    packaging_items = {p.item_number for p in world.packaging.products}
    foreign = next(p for p in world.janitorial.products if p.item_number not in packaging_items)

    as_packaging = await tools.call(world.customer(0), "check_stock", {"item": foreign.item_number})
    as_owner = await tools.call(
        world.customer(0, world.janitorial), "check_stock", {"item": foreign.item_number}
    )
    assert as_packaging.content["error"] == "not_found"
    assert as_owner.content["name"] == foreign.name


async def test_an_order_cannot_be_placed_with_another_businesss_sku(
    tools: ToolRegistry, world: World
) -> None:
    foreign = world.janitorial.products[0].variants[0].sku
    result = await tools.call(
        world.customer(0),
        "place_order",
        {"lines": [{"sku": foreign, "cases": 5}], "idempotency_key": "isolation-foreign-sku"},
    )
    assert result.content["error"] == "order_rejected"
    assert "not a SKU" in result.content["message"]


# --- straight at the database, skipping the application's filters -----------------


async def test_a_query_with_no_filter_returns_only_the_callers_rows(
    db: Database, world: World
) -> None:
    alice = world.customer(0)
    async with db.transaction(alice) as conn:
        orders = await (await conn.execute("SELECT order_number FROM orders")).fetchall()
        accounts = await (await conn.execute("SELECT id FROM accounts")).fetchall()
        products = await (await conn.execute("SELECT count(*) AS n FROM products")).fetchone()
        tenants = await (await conn.execute("SELECT slug FROM tenants")).fetchall()

    seen = {row["order_number"] for row in orders}
    assert seen >= {order.order_number for order in world.account(0).orders}
    assert seen.isdisjoint(others_orders(world, 0))
    assert [row["id"] for row in accounts] == [alice.account_id]
    assert products is not None and products["n"] == len(world.packaging.products)
    assert [row["slug"] for row in tenants] == ["example-packaging"]


def test_every_table_has_row_level_security_or_a_stated_reason_not_to(admin_url: str) -> None:
    unprotected = {name for name, protected, _ in tables(admin_url) if not protected}
    assert unprotected == set(OPEN_TABLES)


async def test_with_no_identity_every_protected_table_is_empty(
    db: Database, admin_url: str, world: World
) -> None:
    readable = [name for name, protected, readable in tables(admin_url) if protected and readable]
    assert {"products", "orders", "chunks", "messages"} <= set(readable)
    async with db.system() as conn:
        for table in readable:
            count = sql.SQL("SELECT count(*) AS n FROM {}").format(sql.Identifier(table))
            row = await (await conn.execute(count)).fetchone()
            assert row is not None and row["n"] == 0, table


async def test_identity_does_not_outlive_its_transaction(app_url: str, world: World) -> None:
    single = Database(app_url, max_size=1)  # one connection, so the next caller reuses it
    await single.open()
    try:
        async with single.transaction(world.customer(0)) as conn:
            seen = await (await conn.execute("SELECT count(*) AS n FROM orders")).fetchone()
        async with single.system() as conn:
            after = await (await conn.execute("SELECT count(*) AS n FROM orders")).fetchone()
    finally:
        await single.close()
    assert seen is not None and seen["n"] > 0
    assert after is not None and after["n"] == 0


async def test_a_row_cannot_be_written_into_another_account(db: Database, world: World) -> None:
    alice, bob = world.customer(0), world.customer(1)
    with pytest.raises(errors.InsufficientPrivilege, match="row-level security"):
        async with db.transaction(alice) as conn:
            await conn.execute(
                "INSERT INTO orders (tenant_id, account_id, status, subtotal, total)"
                " VALUES (%s, %s, 'draft', 1, 1)",
                (alice.tenant_id, bob.account_id),
            )


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE products SET name = 'changed'",
        "DELETE FROM orders",
        "UPDATE orders SET status = 'confirmed'",
        "UPDATE invoices SET amount_paid = amount",
        "SELECT * FROM api_keys",
        "SELECT * FROM audit_log",
        "DELETE FROM audit_log",
        "UPDATE audit_log SET outcome = 'ok'",
    ],
)
async def test_the_application_role_cannot(db: Database, world: World, statement: str) -> None:
    with pytest.raises(errors.InsufficientPrivilege, match="permission denied"):
        async with db.transaction(world.customer(0)) as conn:
            await conn.execute(statement)  # type: ignore[arg-type]


async def test_row_security_cannot_be_switched_off(db: Database, world: World) -> None:
    with pytest.raises(errors.InsufficientPrivilege, match="row-level security"):
        async with db.transaction(world.customer(0)) as conn:
            await conn.execute("SET LOCAL row_security = off")
            await conn.execute("SELECT * FROM orders")


def test_the_application_role_is_not_privileged(admin_url: str) -> None:
    with psycopg.connect(admin_url) as conn:
        row = conn.execute(
            "SELECT rolsuper, rolbypassrls, rolcreaterole FROM pg_roles WHERE rolname = 'yatendi_app'"
        ).fetchone()
        owned = conn.execute(
            "SELECT count(*) FROM pg_tables WHERE tableowner = 'yatendi_app'"
        ).fetchone()
    assert row == (False, False, False)
    assert owned == (0,)
