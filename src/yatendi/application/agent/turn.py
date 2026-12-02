"""One turn of the agent: the customer says something, the agent answers.

The loop is short on purpose. The model proposes; the registry decides whether
a proposed tool call is allowed, validates its input, runs it as the caller and
audits it. Nothing here trusts what the model says about who the customer is
or what they agreed to.

What this module guarantees around the loop:

* one turn at a time per conversation, held by a lease in the database;
* a retried turn (same idempotency key) returns the stored answer and runs no
  tool a second time;
* a turn that fails stores nothing, so the history never holds a tool call
  without its result and a retry starts clean;
* only what a later turn can use is stored: the model's reasoning stays in the
  turn that produced it, and a message the model refused is not remembered;
* bounded work: a cap on model calls per turn, and a deadline shorter than the
  lease, so a turn that is still running cannot lose its conversation.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from yatendi.application.agent.citations import cited, returned_refs
from yatendi.application.agent.prompt import system_prompt
from yatendi.application.ports.chat_model import ChatModel, ModelReply, ToolSpec, Usage
from yatendi.application.ports.clock import Clock
from yatendi.application.ports.conversations import AlreadyDone, ConversationStore
from yatendi.application.ports.knowledge_store import KnowledgeStore
from yatendi.application.ports.orders_repo import OrdersRepository
from yatendi.application.ports.traces import TraceSink
from yatendi.application.tools.registry import ToolRegistry
from yatendi.application.tools.search import KNOWLEDGE_TOOL
from yatendi.application.tracing import span, start_trace
from yatendi.domain.conversation import (
    Message,
    Text,
    ToolCall,
    ToolOutput,
    assistant_text,
    user_text,
)
from yatendi.domain.identity import Forbidden, Principal, Scope

Stopped = Literal["end", "max_steps", "max_tokens", "refusal"]

STEP_LIMIT_REPLY = (
    "I could not finish that within the steps I am allowed for one message. "
    "Please ask again, perhaps one part at a time."
)
REFUSAL_REPLY = (
    "I can't help with that. I can answer questions about the catalog, "
    "the business's policies and your account."
)
CUT_SHORT_REPLY = "The answer came out too long to finish. Please ask a narrower question."
NO_ANSWER_REPLY = "I do not have an answer for that."
_STEP_LIMIT_OUTPUT = (
    '{"error":"step_limit","message":"Not run: no steps left in this turn. '
    'Answer with what you have."}'
)
_EVERYTHING = 1000
MAX_MESSAGE_CHARS = 4000


class MessageRejected(ValueError):
    """The message or its idempotency key is empty or too long."""


@dataclass(frozen=True, slots=True)
class TurnLimits:
    max_steps: int = 6
    history_turns: int = 20
    lease_seconds: int = 90
    deadline_seconds: float = 75.0


class ToolUse(BaseModel):
    name: str
    ok: bool


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


class TurnResult(BaseModel):
    conversation_id: UUID
    reply: str
    citations: list[str] = Field(description="Refs cited in the reply that the agent was given.")
    unsupported_citations: list[str] = Field(
        description="Refs cited in the reply that nothing returned. Expected to be empty."
    )
    tools: list[ToolUse] = Field(description="The tool calls of this turn, in order.")
    stopped: Stopped
    model: str
    usage: TokenUsage
    trace_id: str
    replayed: bool = Field(
        default=False, description="True when this is the stored answer to a retried turn."
    )


class Agent:
    def __init__(
        self,
        *,
        model: ChatModel,
        registry: ToolRegistry,
        conversations: ConversationStore,
        knowledge: KnowledgeStore,
        orders: OrdersRepository,
        clock: Clock,
        traces: TraceSink,
        limits: TurnLimits | None = None,
    ) -> None:
        self._model = model
        self._registry = registry
        self._conversations = conversations
        self._knowledge = knowledge
        self._orders = orders
        self._clock = clock
        self._traces = traces
        self._limits = limits or TurnLimits()

    async def open_conversation(
        self, principal: Principal, conversation_id: UUID | None = None
    ) -> UUID:
        require_customer(principal)
        return await self._conversations.create(principal, conversation_id)

    async def turn(
        self,
        principal: Principal,
        conversation_id: UUID,
        text: str,
        *,
        idempotency_key: str,
        on_text: Callable[[str], Awaitable[None]] | None = None,
    ) -> TurnResult:
        require_customer(principal)
        text = text.strip()
        if not 1 <= len(text) <= MAX_MESSAGE_CHARS:
            raise MessageRejected(
                f"A message must have between 1 and {MAX_MESSAGE_CHARS} characters."
            )
        if not 1 <= len(idempotency_key) <= 200:
            raise MessageRejected("The idempotency key must have between 1 and 200 characters.")

        begun = await self._conversations.begin_turn(
            principal,
            conversation_id,
            idempotency_key,
            hashlib.sha256(text.encode()).hexdigest(),
            lease_seconds=self._limits.lease_seconds,
            history_turns=self._limits.history_turns,
        )
        if isinstance(begun, AlreadyDone):
            return TurnResult.model_validate({**begun.result, "replayed": True})

        facts: dict[str, object] = {
            "tenant": str(principal.tenant_id),
            "actor": principal.kind.value,
            "conversation": str(conversation_id),
            "outcome": "error",
        }
        with start_trace() as trace:
            try:
                async with asyncio.timeout(self._limits.deadline_seconds):
                    exchange = await self._converse(principal, begun.history, text, on_text)
                result = exchange.result(conversation_id, trace.id)
                await self._conversations.complete_turn(
                    principal,
                    conversation_id,
                    idempotency_key,
                    exchange.history(),
                    result.model_dump(mode="json"),
                )
                facts.update(
                    outcome=result.stopped,
                    model=result.model,
                    usage=result.usage.model_dump(),
                    unsupported_citations=len(result.unsupported_citations),
                )
                return result
            except BaseException:
                await asyncio.shield(
                    self._conversations.abandon_turn(principal, conversation_id, idempotency_key)
                )
                raise
            finally:
                self._traces.export(trace, facts)

    async def _converse(
        self,
        principal: Principal,
        history: Sequence[Message],
        text: str,
        on_text: Callable[[str], Awaitable[None]] | None,
    ) -> _Exchange:
        agent, account, standing = await asyncio.gather(
            self._conversations.agent(principal),
            self._orders.account(principal),
            self._knowledge.lookup(principal, None, _EVERYTHING),
        )
        if account is None:
            raise Forbidden("the credential's account does not exist")
        system = system_prompt(agent, standing, account, self._clock.now().date())
        tools = [
            ToolSpec(tool.name, tool.description, tool.input_schema)
            for tool in self._registry.offered_to(principal)
            # With the documents already in the prompt there is nothing left to look up.
            if not (standing and tool.name == KNOWLEDGE_TOOL)
        ]

        new: list[Message] = [user_text(text)]
        used: list[ToolUse] = []
        usage = Usage()
        model = ""
        final: ModelReply | None = None
        for step in range(1, self._limits.max_steps + 1):
            with span("model", step=step) as attrs:
                reply = await self._model.reply(
                    system=system, tools=tools, messages=[*history, *new], on_text=on_text
                )
                attrs.update(model=reply.model, stop=reply.stop, **asdict(reply.usage))
            usage += reply.usage
            model = reply.model
            calls = [block for block in reply.content if isinstance(block, ToolCall)]
            if reply.stop != "tool_use" or not calls:
                final = reply
                break

            new.append(Message("assistant", reply.content))
            if step == self._limits.max_steps:
                # Out of steps. These calls are not run: nothing should happen
                # whose result the customer would never be told about.
                outputs = [ToolOutput(call.id, _STEP_LIMIT_OUTPUT, is_error=True) for call in calls]
            else:
                results = await asyncio.gather(
                    *(self._registry.call(principal, call.name, call.arguments) for call in calls)
                )
                used += [
                    ToolUse(name=call.name, ok=result.ok)
                    for call, result in zip(calls, results, strict=True)
                ]
                outputs = [
                    ToolOutput(call.id, result.as_json(), is_error=not result.ok)
                    for call, result in zip(calls, results, strict=True)
                ]
            # Every result of one step goes back in one message.
            new.append(Message("user", tuple(outputs)))

        answer, stopped = _closing_message(final)
        new.append(answer)
        given = returned_refs([*history, *new]) | {doc.ref for doc in standing}
        refs = cited(answer.text)
        return _Exchange(
            messages=new,
            stopped=stopped,
            citations=[ref for ref in refs if ref in given],
            unsupported=[ref for ref in refs if ref not in given],
            tools=used,
            usage=usage,
            model=model,
        )


@dataclass(frozen=True, slots=True)
class _Exchange:
    messages: list[Message]
    stopped: Stopped
    citations: list[str]
    unsupported: list[str]
    tools: list[ToolUse]
    usage: Usage
    model: str

    def history(self) -> list[Message]:
        """What later turns will be shown of this one."""
        if self.stopped == "refusal":
            # A message the model refused would travel with every later turn of
            # the conversation and be refused again each time. It is answered
            # once and not remembered. Any tool it ran is still in the audit log.
            return []
        return [message.storable() for message in self.messages]

    def result(self, conversation_id: UUID, trace_id: str) -> TurnResult:
        return TurnResult(
            conversation_id=conversation_id,
            reply=self.messages[-1].text,
            citations=self.citations,
            unsupported_citations=self.unsupported,
            tools=self.tools,
            stopped=self.stopped,
            model=self.model,
            usage=TokenUsage(**asdict(self.usage)),
            trace_id=trace_id,
        )


def _closing_message(reply: ModelReply | None) -> tuple[Message, Stopped]:
    """The assistant message that ends the turn. It never contains a tool call."""
    if reply is None:
        return assistant_text(STEP_LIMIT_REPLY), "max_steps"
    if reply.stop == "refusal":
        return assistant_text(REFUSAL_REPLY), "refusal"
    # Only the words are kept. A reply cut off mid-way can end in a half-written
    # tool call, and a call nothing answered would make the history invalid.
    text = "".join(block.text for block in reply.content if isinstance(block, Text)).strip()
    if reply.stop == "max_tokens":
        return assistant_text(text or CUT_SHORT_REPLY), "max_tokens"
    return assistant_text(text or NO_ANSWER_REPLY), "end"


def require_customer(principal: Principal) -> None:
    """Raise `Forbidden` unless this caller may hold a conversation with the agent."""
    principal.require(Scope.AGENT_CHAT)
    if principal.account_id is None:
        raise Forbidden("a conversation needs a credential issued for a customer account")
