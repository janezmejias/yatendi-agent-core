"""Order status and order history, for the account that is asking."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field

from yatendi.application.ports.orders_repo import OrdersRepository
from yatendi.application.tools.registry import Tool, ToolFailure, ToolInput
from yatendi.domain.identity import Principal, Scope
from yatendi.domain.orders import Order, normalize_order_number


class OrderStatusInput(ToolInput):
    order_number: str = Field(
        min_length=4, max_length=32, description="The order number, for example SO-104512."
    )


class OrderLineView(BaseModel):
    sku: str
    item_number: str
    product: str
    cases: int
    case_price: Decimal
    line_total: Decimal


class OrderView(BaseModel):
    order_number: str
    status: str
    placed_on: date
    promised_ship_on: date | None = None
    shipped_on: date | None = None
    delivered_on: date | None = None
    carrier: str | None = None
    tracking_number: str | None = None
    subtotal: Decimal
    shipping_cost: Decimal
    total: Decimal
    lines: list[OrderLineView]


class ListOrdersInput(ToolInput):
    limit: int = Field(default=5, ge=1, le=20, description="How many recent orders to return.")


class OrderSummary(BaseModel):
    order_number: str
    status: str
    placed_on: date
    total: Decimal
    cases: int


class OrderList(BaseModel):
    orders: list[OrderSummary]


def order_view(order: Order) -> OrderView:
    return OrderView(
        order_number=order.order_number,
        status=order.status.value,
        placed_on=order.placed_at.date(),
        promised_ship_on=order.promised_ship_on,
        shipped_on=order.shipped_on,
        delivered_on=order.delivered_on,
        carrier=order.carrier,
        tracking_number=order.tracking_number,
        subtotal=order.subtotal,
        shipping_cost=order.shipping_cost,
        total=order.total,
        lines=[
            OrderLineView(
                sku=line.sku,
                item_number=line.item_number,
                product=line.product_name,
                cases=line.cases,
                case_price=line.case_price,
                line_total=line.line_total,
            )
            for line in order.lines
        ],
    )


def order_tools(orders: OrdersRepository) -> list[Tool[Any]]:
    async def get_order_status(principal: Principal, args: OrderStatusInput) -> OrderView:
        number = normalize_order_number(args.order_number)
        order = await orders.by_number(principal, number) if number else None
        if order is None:
            # The same answer whether the order does not exist or belongs to
            # another account: the reply must not confirm that it exists.
            raise ToolFailure("not_found", f"No order {args.order_number} on this account.")
        return order_view(order)

    async def list_orders(principal: Principal, args: ListOrdersInput) -> OrderList:
        recent = await orders.recent(principal, args.limit)
        return OrderList(
            orders=[
                OrderSummary(
                    order_number=o.order_number,
                    status=o.status.value,
                    placed_on=o.placed_at.date(),
                    total=o.total,
                    cases=sum(line.cases for line in o.lines),
                )
                for o in recent
            ]
        )

    return [
        Tool(
            name="get_order_status",
            description=(
                "Status of one of the customer's own orders: where it is, when it ships or "
                "shipped, tracking, and what is on it. Use it when the customer asks about a "
                "specific order number."
            ),
            input_model=OrderStatusInput,
            output_model=OrderView,
            scopes=frozenset({Scope.ORDERS_READ}),
            mutates=False,
            handler=get_order_status,
        ),
        Tool(
            name="list_orders",
            description=(
                "The customer's most recent orders, newest first, with status and total. Use "
                "it when the customer asks about their orders without giving a number."
            ),
            input_model=ListOrdersInput,
            output_model=OrderList,
            scopes=frozenset({Scope.ORDERS_READ}),
            mutates=False,
            handler=list_orders,
        ),
    ]
