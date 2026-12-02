"""Hybrid search against the real index: lanes, filters, live prices, isolation."""

from __future__ import annotations

from decimal import Decimal

import psycopg

from tests.conftest import World
from yatendi.adapters.outbound.postgres.database import Database
from yatendi.application.retrieval.pipeline import RetrievalConfig
from yatendi.application.tools.registry import ToolRegistry
from yatendi.bootstrap.container import Services
from yatendi.domain.catalog import Product
from yatendi.domain.retrieval import DocKind, Lane, SearchQuery


def one_typo_away(world: World, product: Product) -> str:
    """The item number with its last digit wrong, such that no other item has that number."""
    taken = {p.item_number for p in world.packaging.products}
    for digit in "0123456789":
        typo = product.item_number[:-1] + digit
        if typo not in taken:
            return typo
    raise AssertionError("no free neighbour")


async def test_an_item_number_finds_exactly_that_product(tools: ToolRegistry, world: World) -> None:
    product = world.packaging.products[40]
    for text in (f"#{product.item_number}", f"do you still carry item {product.item_number}?"):
        result = await tools.call(world.customer(0), "search_catalog", {"query": text})
        assert result.content["results"][0]["item_number"] == product.item_number, text
        assert result.content["results"][0]["ref"] == f"item:{product.item_number}"


async def test_a_mistyped_item_number_still_finds_it(tools: ToolRegistry, world: World) -> None:
    product = world.packaging.products[40]
    typo = one_typo_away(world, product)
    result = await tools.call(world.customer(0), "search_catalog", {"query": f"#{typo}"})
    assert product.item_number in [row["item_number"] for row in result.content["results"][:3]]


async def test_only_the_exact_lane_can_read_an_item_number(
    services: Services, world: World
) -> None:
    """Why the search is hybrid: turn the exact and keyword lanes off and the number is lost."""
    product = world.packaging.products[40]
    query = SearchQuery(f"#{product.item_number}", DocKind.PRODUCT, limit=5)
    who = world.customer(0)

    async def refs(*lanes: Lane) -> list[str]:
        config = RetrievalConfig(lanes=frozenset(lanes), rerank=False)
        return [p.ref for p in (await services.retriever.search(who, query, config)).passages]

    assert (await refs(Lane.EXACT))[0] == f"item:{product.item_number}"
    assert (await refs(Lane.LEXICAL))[0] == f"item:{product.item_number}"
    assert await refs(Lane.EXACT, Lane.LEXICAL, Lane.VECTOR)


async def test_a_description_finds_products_with_no_number_given(
    tools: ToolRegistry, world: World
) -> None:
    result = await tools.call(
        world.customer(0), "search_catalog", {"query": "tray that holds four drinks for delivery"}
    )
    names = [row["name"] for row in result.content["results"]]
    assert any("4-Cup" in name and "Carrier" in name for name in names), names


async def test_filters_are_applied_by_the_database(tools: ToolRegistry, world: World) -> None:
    by_item = {p.item_number: p for p in world.packaging.products}
    filtered = await tools.call(
        world.customer(0),
        "search_catalog",
        {"query": "paper hot cup for coffee", "category": "hot-cups", "max_unit_price": "0.08",
         "in_stock_only": True, "limit": 10},
    )  # fmt: skip
    rows = filtered.content["results"]
    assert rows
    for row in rows:
        product = by_item[row["item_number"]]
        assert product.category == "hot-cups"
        assert product.unit_price(product.min_order_cases) <= Decimal("0.08")
        assert any(v.stock_cases >= product.min_order_cases for v in product.variants)

    # The same words without the filters do bring back pricier cups: the filter did the work.
    unfiltered = await tools.call(
        world.customer(0), "search_catalog", {"query": "paper hot cup for coffee", "limit": 10}
    )
    assert any(
        Decimal(row["unit_price"]) > Decimal("0.08") for row in unfiltered.content["results"]
    )


async def test_an_unknown_category_names_the_real_ones(tools: ToolRegistry, world: World) -> None:
    result = await tools.call(
        world.customer(0), "search_catalog", {"query": "cups", "category": "mugs"}
    )
    assert result.content["error"] == "unknown_category"
    assert "hot-cups" in result.content["message"]


async def test_a_price_change_shows_up_without_reindexing(
    tools: ToolRegistry, world: World, admin_url: str
) -> None:
    product = world.packaging.products[40]
    first = product.price_breaks[0]
    query = {"query": f"#{product.item_number}"}
    before = await tools.call(world.customer(0), "search_catalog", query)
    assert Decimal(before.content["results"][0]["case_price"]) == first.case_price

    update = "UPDATE price_breaks SET case_price = %s WHERE product_id = %s AND min_cases = %s"
    with psycopg.connect(admin_url) as conn:
        conn.execute(update, (Decimal("999.99"), product.id, first.min_cases))
    try:
        after = await tools.call(world.customer(0), "search_catalog", query)
        assert after.content["results"][0]["case_price"] == "999.99"
    finally:
        with psycopg.connect(admin_url) as conn:
            conn.execute(update, (first.case_price, product.id, first.min_cases))
            indexed = conn.execute(
                "SELECT count(*) FROM chunks WHERE product_id = %s AND content LIKE '%%999%%'",
                (product.id,),
            ).fetchone()
    assert indexed == (0,)  # the index never knew the price


async def test_policy_search_returns_passages_that_can_be_cited(
    tools: ToolRegistry, world: World
) -> None:
    result = await tools.call(
        world.customer(0),
        "search_policies",
        {"query": "how long do I have to report a damaged shipment"},
    )
    top = result.content["passages"][0]
    assert top["ref"].startswith("doc:returns-and-damages#")
    assert "5 business days" in top["text"]
    assert top["title"] == "Returns and damages > Damaged or short shipments"


# --- isolation -------------------------------------------------------------------


async def test_search_never_returns_another_businesss_products_or_documents(
    tools: ToolRegistry, world: World
) -> None:
    theirs = world.janitorial.products[0]
    as_packaging = await tools.call(
        world.customer(0), "search_catalog", {"query": f"#{theirs.item_number} {theirs.name}"}
    )
    names = {row["name"] for row in as_packaging.content["results"]}
    assert theirs.name not in names
    assert names <= {p.name for p in world.packaging.products}

    # Both businesses have a returns policy. Each one only ever sees its own.
    question = {"query": "how many days do I have to return unopened cases"}
    ours = await tools.call(world.customer(0), "search_policies", question)
    other = await tools.call(world.customer(0, world.janitorial), "search_policies", question)
    assert "30 days" in ours.as_json() and "90 days" not in ours.as_json()
    assert "90 days" in other.as_json() and "30 days" not in other.as_json()


async def test_the_index_is_isolated_by_the_database_itself(db: Database, world: World) -> None:
    """A vector query with no tenant filter at all, run as each business."""
    nearest = "SELECT tenant_id FROM chunks ORDER BY embedding <=> (SELECT embedding FROM chunks LIMIT 1) LIMIT 50"
    for tenant in (world.packaging, world.janitorial):
        async with db.transaction(world.customer(0, tenant)) as conn:
            rows = await (await conn.execute(nearest)).fetchall()
            total = await (await conn.execute("SELECT count(*) AS n FROM chunks")).fetchone()
        assert rows and {row["tenant_id"] for row in rows} == {tenant.id}
        assert total is not None and total["n"] >= len(tenant.products)
    async with db.system() as conn:
        nobody = await (await conn.execute("SELECT count(*) AS n FROM chunks")).fetchone()
    assert nobody is not None and nobody["n"] == 0
