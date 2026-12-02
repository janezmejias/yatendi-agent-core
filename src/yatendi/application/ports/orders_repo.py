from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from yatendi.domain.identity import Principal
from yatendi.domain.orders import Account, DraftOrder, Invoice, Order


@dataclass(frozen=True, slots=True)
class StoredDraft:
    order: Order
    request_hash: str


class OrdersRepository(Protocol):
    """Orders and invoices of the account the principal belongs to.

    No method takes an account. The account is the principal's, so there is no
    argument through which a caller could ask for someone else's.
    """

    async def account(self, principal: Principal) -> Account | None: ...

    async def by_number(self, principal: Principal, order_number: str) -> Order | None: ...

    async def recent(self, principal: Principal, limit: int) -> list[Order]: ...

    async def open_invoices(self, principal: Principal) -> list[Invoice]: ...

    async def by_idempotency_key(self, principal: Principal, key: str) -> StoredDraft | None: ...

    async def create_draft(
        self, principal: Principal, draft: DraftOrder, *, idempotency_key: str, request_hash: str
    ) -> Order | None:
        """Store a draft order. None means the key was taken by a concurrent call."""
        ...
