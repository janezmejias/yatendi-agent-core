from __future__ import annotations

from typing import Protocol

from yatendi.domain.identity import Principal


class RateLimiter(Protocol):
    async def allow(self, principal: Principal) -> bool:
        """Count one tool call by this caller. False once it is over its budget."""
        ...
