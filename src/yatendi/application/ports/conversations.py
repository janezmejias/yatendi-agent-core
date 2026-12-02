from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import UUID

from yatendi.domain.conversation import Message
from yatendi.domain.identity import Principal


class ConversationNotFound(Exception):
    """No such conversation for this caller. Someone else's looks exactly the same."""


class TurnInProgress(Exception):
    """Another turn holds the conversation. The caller should retry shortly."""


class IdempotencyKeyReused(Exception):
    """This key already belongs to a turn with a different message."""


class LeaseLost(Exception):
    """This turn ran past its lease and another one took the conversation."""


@dataclass(frozen=True, slots=True)
class Begun:
    history: tuple[Message, ...]


@dataclass(frozen=True, slots=True)
class AlreadyDone:
    result: Mapping[str, Any]
    """What the turn answered the first time."""


@dataclass(frozen=True, slots=True)
class AgentProfile:
    business: str
    name: str
    instructions: str


class ConversationStore(Protocol):
    async def create(self, principal: Principal, conversation_id: UUID | None = None) -> UUID:
        """Start a conversation. With an id: make sure that one exists, creating it if needed."""
        ...

    async def agent(self, principal: Principal) -> AgentProfile: ...

    async def begin_turn(
        self,
        principal: Principal,
        conversation_id: UUID,
        idempotency_key: str,
        request_hash: str,
        *,
        lease_seconds: int,
        history_turns: int,
    ) -> Begun | AlreadyDone:
        """Take the conversation for one turn, or return the result of a finished retry.

        Raises ConversationNotFound; TurnInProgress if another turn holds the
        conversation; IdempotencyKeyReused if the key was used for another message.
        """
        ...

    async def complete_turn(
        self,
        principal: Principal,
        conversation_id: UUID,
        idempotency_key: str,
        messages: Sequence[Message],
        result: Mapping[str, Any],
    ) -> None:
        """Store the turn's messages and result and release the conversation, atomically.

        Raises LeaseLost, storing nothing, if the turn no longer holds the conversation.
        """
        ...

    async def abandon_turn(
        self, principal: Principal, conversation_id: UUID, idempotency_key: str
    ) -> None:
        """Release the conversation after a turn that failed. Nothing is stored."""
        ...
