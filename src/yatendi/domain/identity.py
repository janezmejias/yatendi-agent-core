"""Who is asking, and what they may do.

A `Principal` is built once, at the edge, from a verified credential. From
there inward nothing looks at credentials again, and nothing accepts an
identity from anywhere else: not from a request body, not from a tool argument,
not from what the model says the user said.

Two levels of tenancy:

* the **tenant** is the business that runs the agent (the wholesaler);
* the **account** is one of that business's customers.

A principal with an account sees that account's orders and invoices and nothing
else. A principal without one acts for the business itself (for example, to
load knowledge) and sees no account data at all.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID


class Scope(StrEnum):
    """A permission names a business action, never a route or an endpoint."""

    AGENT_CHAT = "agent:chat"
    CATALOG_READ = "catalog:read"
    KNOWLEDGE_READ = "knowledge:read"
    KNOWLEDGE_WRITE = "knowledge:write"
    ORDERS_READ = "orders:read"
    ORDERS_WRITE = "orders:write"
    INVOICES_READ = "invoices:read"
    SHIPPING_QUOTE = "shipping:quote"


class ActorKind(StrEnum):
    SESSION = "session"  # a customer signed in to the business's portal
    API_KEY = "api_key"  # an integration, such as an MCP client
    AGENT = "agent"  # another agent, calling over A2A
    WORKER = "worker"  # the background worker, acting for the tenant that owns a job


#: What a signed-in customer may do through the chat.
CUSTOMER_SCOPES: frozenset[Scope] = frozenset(
    {
        Scope.AGENT_CHAT,
        Scope.CATALOG_READ,
        Scope.KNOWLEDGE_READ,
        Scope.ORDERS_READ,
        Scope.ORDERS_WRITE,
        Scope.INVOICES_READ,
        Scope.SHIPPING_QUOTE,
    }
)

#: Read-only preset for keys. Derived, so a new read scope joins it without
#: anyone remembering to add it here.
READ_ONLY_SCOPES: frozenset[Scope] = frozenset(
    scope for scope in Scope if scope.value.endswith(":read") or scope is Scope.SHIPPING_QUOTE
)


class Forbidden(Exception):
    """The caller is known and is not allowed to do this."""


@dataclass(frozen=True, slots=True)
class Principal:
    tenant_id: UUID
    agent_id: UUID
    """The agent this credential was issued for. Knowledge is kept per agent."""
    account_id: UUID | None
    scopes: frozenset[Scope]
    kind: ActorKind
    subject: str
    """Key id or session subject. This is what the audit log records."""

    def missing(self, required: Iterable[Scope]) -> frozenset[Scope]:
        """The required scopes this principal does not hold. Empty means allowed."""
        return frozenset(required) - self.scopes

    def can(self, *required: Scope) -> bool:
        return not self.missing(required)

    def require(self, *required: Scope) -> None:
        missing = self.missing(required)
        if missing:
            raise Forbidden(f"missing scope: {', '.join(sorted(missing))}")


# --- API keys -----------------------------------------------------------------
#
# A key looks like `ak_<16 hex>.<secret>`. The first half is a public id: it
# travels in the clear and is how the row is found. Only the second half is
# secret; it is shown once, at creation, and only its hash is stored.
#
# The secret is 32 random bytes, so a fast hash is the right tool. Slow hashes
# (bcrypt, argon2) exist to protect low-entropy passwords from guessing, and
# there is nothing to guess here.

_KEY_ID = re.compile(r"^ak_[0-9a-f]{16}$")


@dataclass(frozen=True, slots=True)
class NewApiKey:
    key_id: str
    token: str
    """The full credential. Returned once; never stored."""
    secret_hash: bytes


def new_api_key() -> NewApiKey:
    key_id = f"ak_{secrets.token_hex(8)}"
    secret = secrets.token_urlsafe(32)
    return NewApiKey(key_id=key_id, token=f"{key_id}.{secret}", secret_hash=hash_secret(secret))


def split_api_key(token: str) -> tuple[str, str] | None:
    """Split a presented token into (key id, secret), or None if it is malformed."""
    key_id, dot, secret = token.partition(".")
    if not dot or not secret or not _KEY_ID.match(key_id):
        return None
    return key_id, secret


def hash_secret(secret: str) -> bytes:
    return hashlib.sha256(secret.encode()).digest()


def secret_matches(secret: str, stored_hash: bytes) -> bool:
    """Constant-time comparison, so response timing says nothing about the hash."""
    return hmac.compare_digest(hash_secret(secret), stored_hash)


def parse_scopes(values: Iterable[str]) -> frozenset[Scope]:
    """Keep the values that are real scopes; drop the rest.

    Unknown strings are discarded, not raised: a credential issued before a
    scope was renamed should lose that permission, not take the service down.
    """
    known = {scope.value: scope for scope in Scope}
    return frozenset(known[value] for value in values if value in known)
