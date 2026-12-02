"""The MCP door: the tool registry, published over Streamable HTTP.

Nothing here knows what a tool does. Listing asks the registry which tools the
caller may use. Calling hands the name and the arguments to the registry, which
authorizes, validates, runs and audits. The chat loop and the A2A card read the
same registry, so the three cannot disagree.

Decisions worth knowing about:

* The official SDK speaks the protocol: framing, version negotiation, the
  checks between headers and body. This module is only what is specific to
  this service.
* Stateless. Every request stands alone and carries its own credential, so any
  instance can answer it. The 2026-07-28 revision of the protocol works this
  way. Clients of earlier revisions are served the same way, with no session.
* The API key decides who is calling and what they may do. It is read once,
  here, and becomes the `Principal` the registry receives. No argument of a
  tool call can name an account.
* A request with an `Origin` header comes from a browser. The specification
  asks servers to check it, and the list of accepted origins is empty unless
  it is configured.
"""

from __future__ import annotations

from collections.abc import Collection
from contextlib import AbstractAsyncContextManager
from typing import Any, cast

from mcp import MCPError, types
from mcp.server.context import ServerRequestContext
from mcp.server.lowlevel.server import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import Receive, Scope, Send

from yatendi import __version__
from yatendi.adapters.inbound.auth import bearer_token
from yatendi.application.identity import ApiKeyAuthenticator
from yatendi.application.tools.registry import NOT_AVAILABLE, Tool, ToolRegistry
from yatendi.domain.identity import Principal

_INSTRUCTIONS = (
    "Tools of one wholesale business: its catalog and its policies, and the orders, "
    "invoices and shipping quotes of the customer account the API key was issued for. "
    "Prices and stock are read at the time of the call. Results carry a `ref` to cite."
)


class McpDoor:
    """The ASGI application behind `/mcp`."""

    def __init__(
        self,
        registry: ToolRegistry,
        api_keys: ApiKeyAuthenticator,
        *,
        allowed_origins: Collection[str] = (),
    ) -> None:
        self._api_keys = api_keys
        self._allowed_origins = frozenset(allowed_origins)
        self._manager = StreamableHTTPSessionManager(
            app=_server(registry), json_response=True, stateless=True
        )

    def running(self) -> AbstractAsyncContextManager[None]:
        """Held open while the application serves: the SDK runs its handlers in it."""
        return self._manager.run()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        request = Request(scope, receive)
        refusal = await self._refusal(request)
        if refusal is not None:
            await refusal(scope, receive, send)
            return
        await self._manager.handle_request(scope, receive, send)

    async def _refusal(self, request: Request) -> JSONResponse | None:
        """Why this request goes no further, or None once its caller is known."""
        if request.method != "POST":
            # With no sessions there is no stream to open and nothing to end.
            return _problem(405, "method_not_allowed", "This endpoint accepts POST.", Allow="POST")
        origin = request.headers.get("origin")
        if origin is not None and origin not in self._allowed_origins:
            return _problem(403, "forbidden_origin", "This origin may not call the endpoint.")
        token = bearer_token(request.headers.get("authorization"))
        principal = await self._api_keys.authenticate(token or "")
        if principal is None:
            header = {"WWW-Authenticate": "Bearer"}
            return _problem(401, "unauthorized", "A valid API key is required.", **header)
        # The SDK runs handlers in a task of its own. The request is what both
        # sides can see, so the caller's identity travels on it.
        request.state.principal = principal
        return None


def _server(registry: ToolRegistry) -> Server[Any]:
    async def list_tools(
        ctx: ServerRequestContext[Any, Any], _: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        offered = registry.offered_to(_caller(ctx))
        # The list depends on the key: no shared cache may serve it to another caller.
        return types.ListToolsResult(
            tools=[_published(tool) for tool in offered], cache_scope="private"
        )

    async def call_tool(
        ctx: ServerRequestContext[Any, Any], params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        result = await registry.call(_caller(ctx), params.name, params.arguments or {})
        if not result.ok and result.content["error"] == NOT_AVAILABLE:
            # A protocol error, and the same one whether the tool does not
            # exist or this key may not use it.
            raise MCPError(types.INVALID_PARAMS, f"Unknown tool: {params.name}")
        text = types.TextContent(type="text", text=result.as_json())
        if not result.ok:
            # Bad input or a "no" from the business: the calling model can read it and retry.
            return types.CallToolResult(content=[text], is_error=True)
        return types.CallToolResult(content=[text], structured_content=result.content)

    return Server(
        "yatendi-agent-core",
        version=__version__,
        instructions=_INSTRUCTIONS,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


def _published(tool: Tool[Any]) -> types.Tool:
    return types.Tool(
        name=tool.name,
        description=tool.description,
        input_schema=tool.input_schema,
        output_schema=tool.output_schema,
        annotations=types.ToolAnnotations(read_only_hint=not tool.mutates),
    )


def _caller(ctx: ServerRequestContext[Any, Any]) -> Principal:
    return cast(Principal, cast(Request, ctx.request).state.principal)


def _problem(status: int, error: str, message: str, **headers: str) -> JSONResponse:
    return JSONResponse({"error": error, "message": message}, status_code=status, headers=headers)
