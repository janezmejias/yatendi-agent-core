"""Shipping cost for a quantity of one item, from its case pack and the rate card."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Self

from pydantic import BaseModel, Field, model_validator

from yatendi.application.ports.catalog_repo import CatalogRepository
from yatendi.application.ports.orders_repo import OrdersRepository
from yatendi.application.tools.registry import Tool, ToolFailure, ToolInput
from yatendi.application.tools.stock import find_product
from yatendi.domain.catalog import cases_needed
from yatendi.domain.identity import Principal, Scope
from yatendi.domain.shipping import quote


class QuoteShippingInput(ToolInput):
    item: str = Field(
        min_length=4, max_length=16, description="An item number such as #4127, or a SKU."
    )
    cases: int | None = Field(
        default=None, ge=1, le=5000, description="Quantity in cases. Give this or `units`."
    )
    units: int | None = Field(
        default=None,
        ge=1,
        le=5_000_000,
        description="Quantity in single units; it is rounded up to whole cases.",
    )
    destination_postal_code: str | None = Field(
        default=None,
        pattern=r"^\d{5}$",
        description="Five-digit ZIP code to ship to. Omit to use the account's own address.",
    )

    @model_validator(mode="after")
    def _one_quantity(self) -> Self:
        if (self.cases is None) == (self.units is None):
            raise ValueError("give exactly one of `cases` or `units`")
        return self


class ShippingQuoteView(BaseModel):
    item_number: str
    cases: int
    units: int
    destination_postal_code: str
    billable_weight_lb: Decimal
    zone: int
    transit_days: int
    ships_in_days: int
    shipping_cost: Decimal


def shipping_tools(catalog: CatalogRepository, orders: OrdersRepository) -> list[Tool[Any]]:
    async def quote_shipping(principal: Principal, args: QuoteShippingInput) -> ShippingQuoteView:
        product = await find_product(catalog, principal, args.item)
        pack = product.case_pack
        cases = args.cases or cases_needed(args.units or 0, pack.units_per_case)

        destination = args.destination_postal_code
        if destination is None:
            account = await orders.account(principal)
            if account is None:
                raise ToolFailure("destination_required", "Give a destination ZIP code.")
            destination = account.postal_code

        rate = await catalog.shipping_rate(principal, destination)
        if rate is None:
            raise ToolFailure("not_served", f"We do not ship to ZIP code {destination}.")
        result = quote(pack, cases, rate)
        return ShippingQuoteView(
            item_number=product.item_number,
            cases=cases,
            units=cases * pack.units_per_case,
            destination_postal_code=destination,
            billable_weight_lb=result.billable_weight_lb,
            zone=result.zone,
            transit_days=result.transit_days,
            ships_in_days=product.lead_time_days,
            shipping_cost=result.cost,
        )

    return [
        Tool(
            name="quote_shipping",
            description=(
                "Shipping cost and transit time for a quantity of one item, computed from "
                "its case weight and dimensions. Ships to the account's address unless a "
                "destination ZIP code is given."
            ),
            input_model=QuoteShippingInput,
            output_model=ShippingQuoteView,
            scopes=frozenset({Scope.SHIPPING_QUOTE}),
            mutates=False,
            handler=quote_shipping,
        )
    ]
