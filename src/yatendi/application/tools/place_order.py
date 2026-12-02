"""The one tool that changes something: it creates a draft order.

Three things keep a language model from doing damage here:

* The order is a **draft**. Nothing ships and nothing is charged until the
  customer confirms it themselves; the model has no tool for that.
* Everything is **checked in code against the catalog as it is now**: the SKUs
  exist, the quantity meets the minimum and the multiple, the stock is there.
  The price comes from the price breaks. The input has no price field, so
  there is nothing for the model to get wrong or be talked into.
* The call needs an **idempotency key**. A retry (the client's, the model's,
  or the network's) returns the order that was already created.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field

from yatendi.application.ports.catalog_repo import CatalogRepository
from yatendi.application.ports.orders_repo import OrdersRepository
from yatendi.application.tools.orders import OrderLineView, order_view
from yatendi.application.tools.registry import Tool, ToolFailure, ToolInput
from yatendi.domain.identity import Principal, Scope
from yatendi.domain.orders import Order, OrderRejected, RequestedLine, build_draft


class OrderLineInput(ToolInput):
    sku: str = Field(min_length=3, max_length=24, description="A SKU such as 4127-WH.")
    cases: int = Field(ge=1, le=5000, description="Whole cases to order.")


class PlaceOrderInput(ToolInput):
    lines: list[OrderLineInput] = Field(min_length=1, max_length=20)
    idempotency_key: str = Field(
        min_length=8,
        max_length=80,
        description=(
            "A unique string for this order. Reuse the same value when retrying the same "
            "order; use a new one for a different order."
        ),
    )


class DraftOrderView(BaseModel):
    order_number: str
    status: str
    lines: list[OrderLineView]
    subtotal: Decimal
    already_existed: bool
    next_step: str


_NEXT_STEP = (
    "This is a draft. Nothing ships until the customer confirms it in their account. "
    "Shipping cost is added at confirmation."
)


def place_order_tools(catalog: CatalogRepository, orders: OrdersRepository) -> list[Tool[Any]]:
    async def place_order(principal: Principal, args: PlaceOrderInput) -> DraftOrderView:
        if principal.account_id is None:
            raise ToolFailure("account_required", "Orders are placed by a customer account.")

        requested = [RequestedLine(sku=line.sku.upper(), cases=line.cases) for line in args.lines]
        request_hash = _fingerprint(requested)

        # Same key, same order: answer with what was created the first time,
        # even if stock or prices have moved since.
        existing = await orders.by_idempotency_key(principal, args.idempotency_key)
        if existing is not None:
            return _replay(existing.order, existing.request_hash, request_hash)

        products = await catalog.by_skus(principal, [line.sku for line in requested])
        draft = build_draft(requested, products)
        if isinstance(draft, OrderRejected):
            raise ToolFailure("order_rejected", " ".join(draft.problems))

        created = await orders.create_draft(
            principal, draft, idempotency_key=args.idempotency_key, request_hash=request_hash
        )
        if created is None:
            # A concurrent call with the same key won the insert.
            winner = await orders.by_idempotency_key(principal, args.idempotency_key)
            if winner is None:
                raise ToolFailure("conflict", "The order could not be created. Try again.")
            return _replay(winner.order, winner.request_hash, request_hash)
        return _view(created, already_existed=False)

    return [
        Tool(
            name="place_order",
            description=(
                "Create a DRAFT order for the customer from SKUs and case quantities. Only "
                "call it after the customer has stated exactly which SKUs and how many cases "
                "they want. The system validates stock, minimums and multiples and computes "
                "the price; if it rejects the order, tell the customer why."
            ),
            input_model=PlaceOrderInput,
            output_model=DraftOrderView,
            scopes=frozenset({Scope.ORDERS_WRITE}),
            mutates=True,
            handler=place_order,
        )
    ]


def _fingerprint(lines: list[RequestedLine]) -> str:
    canonical = json.dumps(sorted((line.sku, line.cases) for line in lines))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _replay(order: Order, stored_hash: str, request_hash: str) -> DraftOrderView:
    if stored_hash != request_hash:
        raise ToolFailure(
            "idempotency_key_reused",
            f"This idempotency key was already used for order {order.order_number}, which "
            "has different lines. Use a new key for a different order.",
        )
    return _view(order, already_existed=True)


def _view(order: Order, *, already_existed: bool) -> DraftOrderView:
    view = order_view(order)
    return DraftOrderView(
        order_number=view.order_number,
        status=view.status,
        lines=view.lines,
        subtotal=view.subtotal,
        already_existed=already_existed,
        next_step=_NEXT_STEP,
    )
