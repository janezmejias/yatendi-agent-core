"""Open invoices of the account that is asking."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

from pydantic import BaseModel

from yatendi.application.ports.clock import Clock
from yatendi.application.ports.orders_repo import OrdersRepository
from yatendi.application.tools.registry import Tool, ToolInput
from yatendi.domain.identity import Principal, Scope


class OpenInvoicesInput(ToolInput):
    """No arguments: the account is the caller's."""


class InvoiceView(BaseModel):
    invoice_number: str
    order_number: str
    issued_on: date
    due_on: date
    amount: Decimal
    balance: Decimal
    days_overdue: int


class OpenInvoices(BaseModel):
    payment_terms: str | None = None
    invoices: list[InvoiceView]
    total_balance: Decimal
    overdue_balance: Decimal


def invoice_tools(orders: OrdersRepository, clock: Clock) -> list[Tool[Any]]:
    async def list_open_invoices(principal: Principal, _: OpenInvoicesInput) -> OpenInvoices:
        today = clock.now().date()
        account = await orders.account(principal)
        invoices = await orders.open_invoices(principal)
        views = [
            InvoiceView(
                invoice_number=i.invoice_number,
                order_number=i.order_number,
                issued_on=i.issued_on,
                due_on=i.due_on,
                amount=i.amount,
                balance=i.balance,
                days_overdue=i.days_overdue(today),
            )
            for i in invoices
        ]
        return OpenInvoices(
            payment_terms=account.payment_terms if account else None,
            invoices=views,
            total_balance=sum((v.balance for v in views), Decimal(0)),
            overdue_balance=sum((v.balance for v in views if v.days_overdue), Decimal(0)),
        )

    return [
        Tool(
            name="list_open_invoices",
            description=(
                "The customer's unpaid invoices with due dates, balances and how many days "
                "each is overdue, plus the account's payment terms."
            ),
            input_model=OpenInvoicesInput,
            output_model=OpenInvoices,
            scopes=frozenset({Scope.INVOICES_READ}),
            mutates=False,
            handler=list_open_invoices,
        )
    ]
