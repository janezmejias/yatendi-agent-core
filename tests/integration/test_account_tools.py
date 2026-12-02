"""The account tools against the seeded data."""

from __future__ import annotations

from decimal import Decimal

import psycopg

from seed.accounts import rate_card
from tests.conftest import TODAY, World
from yatendi.application.tools.registry import ToolRegistry
from yatendi.domain.catalog import Product
from yatendi.domain.shipping import quote


def orderable(world: World, cases_over_minimum: int = 0) -> tuple[Product, str, int]:
    """A product, one of its SKUs and a quantity that is in stock and allowed."""
    for product in world.packaging.products:
        cases = product.min_order_cases + cases_over_minimum * product.order_multiple_cases
        for variant in product.variants:
            if variant.stock_cases >= cases:
                return product, variant.sku, cases
    raise AssertionError("the seed has nothing orderable")


async def test_order_status_reports_the_order(tools: ToolRegistry, world: World) -> None:
    order = world.account(0).orders[-1]
    result = await tools.call(
        world.customer(0), "get_order_status", {"order_number": order.order_number}
    )
    assert result.ok
    assert result.content["status"] == order.status.value
    assert Decimal(result.content["total"]) == order.total
    assert [line["sku"] for line in result.content["lines"]] == [line.sku for line in order.lines]
    # However the customer types it, it is the same order.
    loose = order.order_number.replace("SO-", "so ")
    assert (await tools.call(world.customer(0), "get_order_status", {"order_number": loose})).ok


async def test_recent_orders_come_newest_first(tools: ToolRegistry, world: World) -> None:
    result = await tools.call(world.customer(0), "list_orders", {"limit": 3})
    newest = sorted(world.account(0).orders, key=lambda o: o.placed_at, reverse=True)[:3]
    assert [o["order_number"] for o in result.content["orders"]] == [o.order_number for o in newest]


async def test_open_invoices_add_up(tools: ToolRegistry, world: World) -> None:
    seeded = [i for i in world.account(2).invoices if i.balance > 0]
    result = await tools.call(world.customer(2), "list_open_invoices", {})
    assert result.content["payment_terms"] == world.account(2).account.payment_terms
    assert len(result.content["invoices"]) == len(seeded)
    assert Decimal(result.content["total_balance"]) == sum(i.balance for i in seeded)
    assert Decimal(result.content["overdue_balance"]) == sum(
        i.balance for i in seeded if i.days_overdue(TODAY)
    )


async def test_price_and_stock_are_read_at_the_moment_of_asking(
    tools: ToolRegistry, world: World, admin_url: str
) -> None:
    product = world.packaging.products[0]
    sku = product.variants[0].sku
    before = await tools.call(world.customer(0), "check_stock", {"item": f"#{product.item_number}"})
    assert before.content["variants"][0]["cases_in_stock"] == product.variants[0].stock_cases
    assert (
        Decimal(before.content["price_breaks"][0]["case_price"])
        == product.price_breaks[0].case_price
    )

    with psycopg.connect(admin_url) as conn:  # the business changes its catalog
        conn.execute(
            "UPDATE variants SET stock_cases = 777 WHERE sku = %s AND product_id = %s",
            (sku, product.id),
        )
        conn.execute(
            "UPDATE price_breaks SET case_price = 12.34 WHERE product_id = %s AND min_cases = %s",
            (product.id, product.price_breaks[0].min_cases),
        )
    try:
        after = await tools.call(world.customer(0), "check_stock", {"item": sku})
        assert after.content["variants"][0]["cases_in_stock"] == 777
        assert after.content["price_breaks"][0]["case_price"] == "12.34"
    finally:
        with psycopg.connect(admin_url) as conn:
            conn.execute(
                "UPDATE variants SET stock_cases = %s WHERE sku = %s AND product_id = %s",
                (product.variants[0].stock_cases, sku, product.id),
            )
            conn.execute(
                "UPDATE price_breaks SET case_price = %s WHERE product_id = %s AND min_cases = %s",
                (product.price_breaks[0].case_price, product.id, product.price_breaks[0].min_cases),
            )


async def test_shipping_is_quoted_from_the_case_pack(tools: ToolRegistry, world: World) -> None:
    product = world.packaging.products[0]
    account = world.account(0).account
    units = product.case_pack.units_per_case * 3 + 1  # one unit over three cases
    expected = quote(product.case_pack, 4, rate_card()[account.postal_code[0]])

    home = await tools.call(
        world.customer(0), "quote_shipping", {"item": product.item_number, "units": units}
    )
    assert home.content["cases"] == 4
    assert home.content["destination_postal_code"] == account.postal_code
    assert Decimal(home.content["shipping_cost"]) == expected.cost

    away = await tools.call(
        world.customer(0),
        "quote_shipping",
        {"item": product.item_number, "cases": 4, "destination_postal_code": "60607"},
    )
    assert away.content["zone"] == rate_card()["6"].zone
    both = await tools.call(
        world.customer(0), "quote_shipping", {"item": product.item_number, "cases": 4, "units": 10}
    )
    assert both.content["error"] == "invalid_input"


async def test_placing_an_order_creates_a_draft_priced_by_the_system(
    tools: ToolRegistry, world: World, admin_url: str
) -> None:
    product, sku, cases = orderable(world, cases_over_minimum=4)
    alice = world.customer(0)
    request = {"lines": [{"sku": sku, "cases": cases}], "idempotency_key": "test-order-0001"}

    first = await tools.call(alice, "place_order", request)
    assert first.ok, first.content
    assert first.content["status"] == "draft"
    assert first.content["already_existed"] is False
    assert Decimal(first.content["subtotal"]) == product.case_price(cases) * cases

    # A retry with the same key is the same order, not a second one.
    again = await tools.call(alice, "place_order", request)
    assert again.content["order_number"] == first.content["order_number"]
    assert again.content["already_existed"] is True

    # The same key for something else is refused.
    other = {**request, "lines": [{"sku": sku, "cases": cases + product.order_multiple_cases}]}
    assert (await tools.call(alice, "place_order", other)).content[
        "error"
    ] == "idempotency_key_reused"

    # A price cannot be supplied: there is no field for one.
    priced = {
        **request,
        "idempotency_key": "test-order-0002",
        "lines": [{"sku": sku, "cases": cases, "case_price": "0.01"}],
    }
    assert (await tools.call(alice, "place_order", priced)).content["error"] == "invalid_input"

    with psycopg.connect(admin_url) as conn:
        drafts = conn.execute(
            "SELECT count(*) FROM orders WHERE idempotency_key LIKE 'test-order-%'"
        ).fetchone()
        audit = conn.execute(
            "SELECT outcome, subject FROM audit_log WHERE tool = 'place_order' AND arguments->>'idempotency_key' LIKE 'test-order-%' ORDER BY id"
        ).fetchall()
    assert drafts == (1,)
    assert [row[0] for row in audit] == ["ok", "ok", "failed", "invalid"]
    assert {row[1] for row in audit} == {alice.subject}


async def test_an_order_below_the_minimum_or_over_stock_is_rejected(
    tools: ToolRegistry, world: World
) -> None:
    product = next(p for p in world.packaging.products if p.min_order_cases > 1)
    sku = product.variants[0].sku
    below = await tools.call(
        world.customer(0),
        "place_order",
        {"lines": [{"sku": sku, "cases": 1}], "idempotency_key": "test-reject-0001"},
    )
    assert below.content["error"] == "order_rejected"
    assert "minimum order" in below.content["message"]

    huge = await tools.call(
        world.customer(0),
        "place_order",
        {"lines": [{"sku": sku, "cases": 5000}], "idempotency_key": "test-reject-0002"},
    )
    assert "in stock" in huge.content["message"]
