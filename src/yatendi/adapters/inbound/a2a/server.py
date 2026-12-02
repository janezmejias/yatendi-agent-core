"""The A2A door: another agent sends a message, and the agent answers it.

A message becomes one turn of the same agent the chat door talks to, run as the
same kind of `Principal`, with the same tools and the same rules. The agent
card is written from the tool registry, like the MCP tool list, so what the
agent says it can do is what it can do.

Decisions worth knowing about:

* The official SDK speaks the protocol: the JSON-RPC envelope, the required
  fields of a message, the `A2A-Version` header, the error codes. This module
  implements the SDK's `RequestHandler` interface under it.
* A message is answered with a message, and there are no tasks. A turn is one
  short request and its conversation is already kept in Postgres, so there is
  nothing to poll, resume or cancel. The SDK's default handler is built around
  tasks and keeps them in the process, which is state this service has nowhere
  else.
* The API key decides who is calling, as in the MCP door. The card is public.
  Everything else needs a key that may talk to the agent, and the extended
  card tells that caller which skills its key allows.
* `contextId` names a conversation of the caller's account, and `messageId` is
  the idempotency key of the turn: a message sent twice is answered once, and
  its tools run once.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable
from typing import Any, NoReturn, cast
from uuid import NAMESPACE_OID, uuid5

from a2a.helpers import get_message_text
from a2a.server.context import ServerCallContext
from a2a.server.events import Event
from a2a.server.request_handlers import RequestHandler, validate_request_params
from a2a.server.routes import (
    DefaultServerCallContextBuilder,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    GetExtendedAgentCardRequest,
    HTTPAuthSecurityScheme,
    ListTasksRequest,
    ListTasksResponse,
    Message,
    Part,
    Role,
    SecurityRequirement,
    SecurityScheme,
    SendMessageRequest,
    StringList,
)
from a2a.utils import TransportProtocol
from a2a.utils.constants import PROTOCOL_VERSION_CURRENT
from a2a.utils.errors import (
    A2AError,
    ContentTypeNotSupportedError,
    InternalError,
    InvalidParamsError,
    PushNotificationNotSupportedError,
    TaskNotFoundError,
    UnsupportedOperationError,
)
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import BaseRoute
from starlette.types import Receive, Send
from starlette.types import Scope as AsgiScope

from yatendi import __version__
from yatendi.adapters.inbound.auth import api_key_caller, problem, unauthorized
from yatendi.application.agent.turn import Agent, MessageRejected, require_customer
from yatendi.application.identity import ApiKeyAuthenticator
from yatendi.application.ports.chat_model import ModelUnavailable
from yatendi.application.ports.conversations import IdempotencyKeyReused, LeaseLost, TurnInProgress
from yatendi.application.tools.registry import Tool, ToolRegistry
from yatendi.domain.identity import Forbidden, Principal, Scope

logger = logging.getLogger(__name__)

A2A_PATH = "/a2a"

_DESCRIPTION = (
    "The customer-facing agent of a wholesale business. It answers from the catalog and "
    "the business's policies, and about the orders, invoices and shipping quotes of the "
    "customer account its caller's API key was issued for."
)
_KEY = "apiKey"
_CALLER = "principal"
_CONVERSATIONS = uuid5(NAMESPACE_OID, "yatendi.a2a.context")
# The card changes when the service is deployed, not between requests.
_CARD_CACHE = "public, max-age=300"


class A2aDoor:
    """The ASGI application behind `/a2a`, and the routes of the public card."""

    def __init__(
        self,
        agent: Agent,
        registry: ToolRegistry,
        api_keys: ApiKeyAuthenticator,
        *,
        public_url: str,
    ) -> None:
        self._api_keys = api_keys
        url = public_url.rstrip("/") + A2A_PATH
        (rpc,) = create_jsonrpc_routes(
            _Handler(agent, registry, url), rpc_url=A2A_PATH, context_builder=_WithCaller()
        )
        self._rpc = cast("Callable[[Request], Awaitable[Response]]", rpc.endpoint)
        self.card_routes: list[BaseRoute] = list(
            create_agent_card_routes(_card(registry.tools, url), cache_control=_CARD_CACHE)
        )

    async def __call__(self, scope: AsgiScope, receive: Receive, send: Send) -> None:
        request = Request(scope, receive)
        response = await self._refusal(request) or await self._rpc(request)
        await response(scope, receive, send)

    async def _refusal(self, request: Request) -> Response | None:
        """Why this request goes no further, or None once its caller is known."""
        if request.method != "POST":
            return problem(405, "method_not_allowed", "This endpoint accepts POST.", Allow="POST")
        principal = await api_key_caller(request, self._api_keys)
        if principal is None:
            return unauthorized()
        try:
            require_customer(principal)
        except Forbidden as error:
            return problem(403, "forbidden", str(error))
        request.state.principal = principal
        return None


class _WithCaller(DefaultServerCallContextBuilder):
    """Hands the SDK's call context the caller the door has just authenticated."""

    def build(self, request: Request) -> ServerCallContext:
        context = super().build(request)  # the headers, where the SDK reads the version
        context.state[_CALLER] = request.state.principal
        return context


def _caller(context: ServerCallContext) -> Principal:
    return cast(Principal, context.state[_CALLER])


class _Handler(RequestHandler):
    """What the SDK calls once a request is parsed and checked."""

    def __init__(self, agent: Agent, registry: ToolRegistry, url: str) -> None:
        self._agent = agent
        self._registry = registry
        self._url = url

    @validate_request_params
    async def on_message_send(
        self, params: SendMessageRequest, context: ServerCallContext
    ) -> Message:
        caller = _caller(context)
        said = params.message
        if said.task_id:
            raise TaskNotFoundError  # no task is ever created, so none can be continued
        if any(part.WhichOneof("content") != "text" for part in said.parts):
            raise ContentTypeNotSupportedError(message="This agent reads text parts only.")
        # A first message names no conversation. Its own id names one, so that
        # sending it again lands in the same place and is answered once.
        context_id = said.context_id or said.message_id
        conversation = uuid5(_CONVERSATIONS, f"{caller.agent_id}/{caller.account_id}/{context_id}")
        try:
            await self._agent.open_conversation(caller, conversation)
            result = await self._agent.turn(
                caller, conversation, get_message_text(said), idempotency_key=said.message_id
            )
        except Exception as error:
            raise _failure(error) from error
        return Message(
            message_id=str(uuid5(conversation, said.message_id)),  # the same answer, the same id
            context_id=context_id,
            role=Role.ROLE_AGENT,
            parts=[Part(text=result.reply)],
            metadata={"citations": result.citations, "replayed": result.replayed},
        )

    async def on_get_extended_agent_card(
        self, params: GetExtendedAgentCardRequest, context: ServerCallContext
    ) -> AgentCard:
        # The public card lists every skill. This one lists those the caller's key allows.
        return _card(self._registry.offered_to(_caller(context)), self._url)

    # The rest of the protocol is about tasks, streams and push notifications.
    # This agent has none of them, and says so in the protocol's own terms.

    async def on_list_tasks(
        self, params: ListTasksRequest, context: ServerCallContext
    ) -> ListTasksResponse:
        return ListTasksResponse()

    async def _no_such_task(self, params: object, context: ServerCallContext) -> None:
        return None  # the SDK answers "task not found"

    async def _no_stream(self, params: object, context: ServerCallContext) -> AsyncGenerator[Event]:
        raise UnsupportedOperationError(message="This agent does not stream. Use SendMessage.")
        yield  # never reached: it makes this the async generator the SDK expects

    async def _no_push(self, params: object, context: ServerCallContext) -> NoReturn:
        raise PushNotificationNotSupportedError

    on_get_task = on_cancel_task = _no_such_task
    on_message_send_stream = on_subscribe_to_task = _no_stream
    on_create_task_push_notification_config = on_get_task_push_notification_config = _no_push
    on_list_task_push_notification_configs = on_delete_task_push_notification_config = _no_push


def _failure(error: Exception) -> A2AError:
    """What the calling agent is told when a turn fails.

    Every failure passes through here because the SDK would otherwise send the
    text of an exception it does not know to the caller.
    """
    match error:
        case MessageRejected():
            return InvalidParamsError(message=str(error))
        case IdempotencyKeyReused():
            message = "This messageId was already used for a different message."
            return InvalidParamsError(message=message)
        case TurnInProgress() | LeaseLost():
            # The protocol has no code for "busy": an internal error that says to retry.
            message = "Another message of this conversation is being answered. Retry shortly."
            return InternalError(message=message)
        case ModelUnavailable():
            message = "The language model is not available right now. Retry later."
            return InternalError(message=message)
        case TimeoutError():
            return InternalError(message="The turn took too long.")
    logger.exception("unhandled error", exc_info=error)
    return InternalError(message="Something went wrong.")


def _card(tools: Iterable[Tool[Any]], url: str) -> AgentCard:
    return AgentCard(
        name="Yatendi agent",
        description=_DESCRIPTION,
        version=__version__,
        supported_interfaces=[
            AgentInterface(
                url=url,
                protocol_binding=TransportProtocol.JSONRPC,
                protocol_version=PROTOCOL_VERSION_CURRENT,
            )
        ],
        capabilities=AgentCapabilities(
            streaming=False, push_notifications=False, extended_agent_card=True
        ),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=[_skill(tool) for tool in tools],
        security_schemes={
            _KEY: SecurityScheme(
                http_auth_security_scheme=HTTPAuthSecurityScheme(
                    scheme="Bearer",
                    description="An API key the business issued for one of its customer accounts.",
                )
            )
        },
        security_requirements=[
            SecurityRequirement(schemes={_KEY: StringList(list=[Scope.AGENT_CHAT.value])})
        ],
    )


def _skill(tool: Tool[Any]) -> AgentSkill:
    """A tool of the registry, as a skill another agent can ask for in words."""
    return AgentSkill(
        id=tool.name,
        name=tool.name.replace("_", " ").capitalize(),
        description=tool.description,
        tags=[
            *sorted(scope.value for scope in tool.scopes),
            "changes data" if tool.mutates else "read-only",
        ],
    )
