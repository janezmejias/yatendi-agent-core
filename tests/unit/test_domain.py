"""The business rules, with no database and no framework."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from uuid import uuid4

import pytest

from yatendi.domain.catalog import (
    CasePack,
    PriceBreak,
    Product,
    Variant,
    cases_needed,
    item_number_of,
    quantity_problem,
)
from yatendi.domain.identity import (
    CUSTOMER_SCOPES,
    READ_ONLY_SCOPES,
    Scope,
    new_api_key,
    parse_scopes,
    secret_matches,
    split_api_key,
)
from yatendi.domain.orders import (
    DraftOrder,
    Invoice,
    OrderRejected,
    RequestedLine,
    build_draft,
    normalize_order_number,
)
from yatendi.domain.shipping import ZoneRate, billable_weight_per_case, quote


def cup(**overrides: object) -> Product:
    fields: dict[str, object] = {
        "id": uuid4(),
        "item_number": "4127",
        "name": "12 oz Double-Wall Paper Hot Cup",
        "category": "hot-cups",
        "description": "",
        "attributes": {},
        "ordering_rules": "",
        "min_order_cases": 2,
        "order_multiple_cases": 1,
        "lead_time_days": 2,
        "case_pack": CasePack(500, Decimal("14.0"), Decimal(22), Decimal(18), Decimal(24)),
        "price_breaks": (
            PriceBreak(2, Decimal("60.00")),
            PriceBreak(5, Decimal("58.20")),
            PriceBreak(10, Decimal("56.40")),
        ),
        "variants": (
            Variant("4127-WH", "white", None, 40, None),
            Variant("4127-BK", "black", None, 3, date(2026, 7, 1)),
        ),
    }
    return Product(**{**fields, **overrides})  # type: ignore[arg-type]


def catalog_of(product: Product) -> dict[str, Product]:
    return {variant.sku: product for variant in product.variants}


# --- pricing --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cases", "expected"),
    [(1, "60.00"), (2, "60.00"), (4, "60.00"), (5, "58.20"), (9, "58.20"), (10, "56.40"), (400, "56.40")],
)  # fmt: skip
def test_case_price_is_the_deepest_break_reached(cases: int, expected: str) -> None:
    assert cup().case_price(cases) == Decimal(expected)


def test_unit_price_divides_the_case_price() -> None:
    assert cup().unit_price(2) == Decimal("0.1200")
    assert cup().unit_price(10) == Decimal("0.1128")


def test_units_are_rounded_up_to_whole_cases() -> None:
    assert cases_needed(2000, 500) == 4
    assert cases_needed(2001, 500) == 5
    assert cases_needed(1, 500) == 1


@pytest.mark.parametrize(
    ("text", "expected"),
    [("#4127", "4127"), ("4127", "4127"), (" 4127-WH ", "4127"), ("412", None), ("cups", None)],
)
def test_item_number_is_read_from_an_item_or_a_sku(text: str, expected: str | None) -> None:
    assert item_number_of(text) == expected


def test_quantity_must_meet_the_minimum_and_the_multiple() -> None:
    product = cup(min_order_cases=5, order_multiple_cases=5)
    assert "minimum order" in (quantity_problem(product, 3) or "")
    assert "multiples of 5" in (quantity_problem(product, 12) or "")
    assert quantity_problem(product, 15) is None


# --- shipping -------------------------------------------------------------------

RATE = ZoneRate(4, Decimal("0.66"), Decimal(22), Decimal("1.25"), 3)


def test_a_bulky_light_case_is_billed_by_its_size() -> None:
    pack = CasePack(500, Decimal("14.0"), Decimal(22), Decimal(18), Decimal(24))
    # 22 * 18 * 24 / 139 = 68.4 lb of space against 14 lb on the scale
    assert billable_weight_per_case(pack) == Decimal(69)


def test_a_dense_case_is_billed_by_its_weight() -> None:
    pack = CasePack(1, Decimal("31.0"), Decimal(10), Decimal(10), Decimal(10))
    assert billable_weight_per_case(pack) == Decimal(31)


def test_quote_adds_freight_and_handling_and_respects_the_minimum() -> None:
    pack = CasePack(500, Decimal("14.0"), Decimal(22), Decimal(18), Decimal(24))
    four = quote(pack, 4, RATE)
    assert four.billable_weight_lb == Decimal(276)
    assert four.cost == Decimal("187.16")  # 276 * 0.66 + 4 * 1.25
    light = quote(CasePack(1, Decimal(2), Decimal(4), Decimal(4), Decimal(4)), 1, RATE)
    assert light.cost == Decimal("23.25")  # the 22.00 minimum + 1.25 handling


# --- placing an order -----------------------------------------------------------


def test_a_valid_order_is_priced_from_the_price_breaks() -> None:
    product = cup()
    draft = build_draft([RequestedLine("4127-WH", 5)], catalog_of(product))
    assert isinstance(draft, DraftOrder)
    assert draft.lines[0].case_price == Decimal("58.20")
    assert draft.subtotal == Decimal("291.00")


def test_variants_of_one_product_combine_to_reach_a_break() -> None:
    product = cup()
    draft = build_draft(
        [RequestedLine("4127-WH", 3), RequestedLine("4127-BK", 2)], catalog_of(product)
    )
    assert isinstance(draft, DraftOrder)
    assert {line.case_price for line in draft.lines} == {Decimal("58.20")}


@pytest.mark.parametrize(
    ("lines", "reason"),
    [
        ([RequestedLine("9999-XX", 5)], "not a SKU"),
        ([RequestedLine("4127-WH", 1)], "minimum order"),
        ([RequestedLine("4127-BK", 4)], "3 in stock"),
        ([RequestedLine("4127-WH", 0)], "at least one case"),
        ([], "at least one line"),
    ],
)
def test_an_order_that_breaks_a_rule_is_rejected_with_the_reason(
    lines: list[RequestedLine], reason: str
) -> None:
    result = build_draft(lines, catalog_of(cup()))
    assert isinstance(result, OrderRejected)
    assert any(reason in problem for problem in result.problems)


def test_every_problem_is_reported_not_just_the_first() -> None:
    result = build_draft(
        [RequestedLine("9999-XX", 5), RequestedLine("4127-BK", 50)], catalog_of(cup())
    )
    assert isinstance(result, OrderRejected)
    assert len(result.problems) == 2


def test_order_numbers_are_normalized() -> None:
    assert normalize_order_number("so 104512") == "SO-104512"
    assert normalize_order_number("#104512") == "SO-104512"
    assert normalize_order_number("my order") is None


def test_an_invoice_is_overdue_only_while_a_balance_remains() -> None:
    today = date(2026, 6, 15)
    due = today - timedelta(days=10)
    unpaid = Invoice("INV-1", "SO-1", due, due, Decimal(100), Decimal(0))
    paid = Invoice("INV-2", "SO-2", due, due, Decimal(100), Decimal(100))
    assert unpaid.days_overdue(today) == 10
    assert paid.days_overdue(today) == 0


# --- identity -------------------------------------------------------------------


def test_only_the_hash_of_an_api_key_is_kept() -> None:
    key = new_api_key()
    parts = split_api_key(key.token)
    assert parts is not None
    key_id, secret = parts
    assert key_id == key.key_id
    assert secret.encode() not in key.secret_hash
    assert secret_matches(secret, key.secret_hash)
    assert not secret_matches(secret + "x", key.secret_hash)


@pytest.mark.parametrize("token", ["", "ak_123", "ak_0123456789abcdef", "nope.secret", "ak_XYZ.s"])
def test_malformed_api_keys_are_rejected_before_any_lookup(token: str) -> None:
    assert split_api_key(token) is None


def test_unknown_scopes_are_dropped_not_trusted() -> None:
    assert parse_scopes(["orders:read", "orders:delete", "*"]) == {Scope.ORDERS_READ}


def test_read_only_keys_cannot_write() -> None:
    assert Scope.ORDERS_WRITE not in READ_ONLY_SCOPES
    assert Scope.KNOWLEDGE_WRITE not in READ_ONLY_SCOPES
    assert Scope.ORDERS_WRITE in CUSTOMER_SCOPES
