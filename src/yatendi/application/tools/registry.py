"""One definition per tool, three consumers.

A tool is declared once: its name, what it is for, the shape of its input, the
scopes it needs, and the function that runs it. The chat loop, the MCP server
and the A2A agent card are all built from this registry, so the three cannot
drift apart, and there is exactly one place where a call is counted against
the caller's budget, authorized, validated, timed and audited.

What a tool can never be given is an identity. The handler receives the
`Principal` from the registry, which received it from the edge. Input models
reject unknown fields, so a model that adds `"account_id": ...` to its
arguments gets a validation error, not someone else's data.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from yatendi.application.ports.audit_log import AuditEntry, AuditLog, Outcome
from yatendi.application.ports.rate_limiter import RateLimiter
from yatendi.application.tracing import span
from yatendi.domain.identity import Principal, Scope

logger = logging.getLogger(__name__)

_MAX_AUDITED_ARGUMENT_CHARS = 4000

NOT_AVAILABLE = "not_available"
"""The error of a call to a tool that does not exist or the caller may not use."""
RATE_LIMITED = "rate_limited"


class ToolInput(BaseModel):
    """Base for every tool input: unknown fields are an error, not ignored."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ToolFailure(Exception):
    """The tool ran and the answer is "no", with a reason the caller can act on."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class Tool[InputT: ToolInput]:
    name: str
    description: str
    input_model: type[InputT]
    output_model: type[BaseModel]
    scopes: frozenset[Scope]
    mutates: bool
    handler: Callable[[Principal, InputT], Awaitable[BaseModel]]

    @property
    def input_schema(self) -> dict[str, Any]:
        return self.input_model.model_json_schema()

    @property
    def output_schema(self) -> dict[str, Any]:
        # The shape of what is sent, not of what would be accepted: an amount
        # leaves as a string, and a field with no value is left out.
        return self.output_model.model_json_schema(mode="serialization")


@dataclass(frozen=True, slots=True)
class ToolResult:
    ok: bool
    content: dict[str, Any]
    """JSON-ready. The tool's output, or `{"error": code, "message": text}`."""

    def as_json(self) -> str:
        return json.dumps(self.content, separators=(",", ":"))


class ToolRegistry:
    def __init__(
        self,
        tools: Iterable[Tool[Any]],
        *,
        audit: AuditLog,
        limiter: RateLimiter,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._tools: dict[str, Tool[Any]] = {}
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"two tools are named {tool.name!r}")
            self._tools[tool.name] = tool
        self._audit = audit
        self._limiter = limiter
        self._timeout = timeout_seconds

    @property
    def tools(self) -> list[Tool[Any]]:
        """Every tool, to describe what the agent can do. What a caller may use is `offered_to`."""
        return list(self._tools.values())

    def offered_to(self, principal: Principal) -> list[Tool[Any]]:
        """The tools this caller may use. The others are not even listed."""
        return [tool for tool in self._tools.values() if principal.can(*tool.scopes)]

    async def call(
        self, principal: Principal, name: str, arguments: Mapping[str, object]
    ) -> ToolResult:
        if not await self._limiter.allow(principal):
            # Counted, and not audited: a flood of calls must not be able to
            # grow the audit log. Nothing else runs for it.
            return _error(RATE_LIMITED, "Too many tool calls. Wait a minute and try again.")
        started = time.perf_counter()
        with span(f"tool:{name}") as attrs:
            outcome, result, audited, detail = await self._run(principal, name, arguments)
            attrs["outcome"] = outcome
        entry = AuditEntry(
            tool=name,
            arguments=audited,
            outcome=outcome,
            detail=detail,
            duration_ms=int((time.perf_counter() - started) * 1000),
        )
        try:
            await self._audit.record(principal, entry)
        except Exception:
            # No audit record, no answer. For the one tool that changes something
            # the caller retries with the same idempotency key and gets the
            # order that was already created.
            logger.exception("audit write failed for tool %s", name)
            return _error("internal_error", "The request could not be recorded. Try again.")
        return result

    async def _run(
        self, principal: Principal, name: str, arguments: Mapping[str, object]
    ) -> tuple[Outcome, ToolResult, Mapping[str, object], str | None]:
        raw = _auditable(arguments)
        tool = self._tools.get(name)
        if tool is None or not principal.can(*tool.scopes):
            # One answer for "does not exist" and "not yours": the reply does
            # not confirm which tools exist beyond the ones the caller holds.
            missing = sorted(principal.missing(tool.scopes)) if tool else []
            detail = f"missing {missing}" if tool else "unknown tool"
            message = f"No tool named {name!r} is available to this caller."
            return "denied", _error(NOT_AVAILABLE, message), raw, detail

        try:
            parsed = tool.input_model.model_validate(arguments)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(part) for part in error['loc']) or 'input'}: {error['msg']}"
                for error in exc.errors()
            )
            return "invalid", _error("invalid_input", problems), raw, problems

        audited = parsed.model_dump(mode="json", exclude_none=True)
        try:
            async with asyncio.timeout(self._timeout):
                output = await tool.handler(principal, parsed)
        except ToolFailure as failure:
            return "failed", _error(failure.code, failure.message), audited, failure.code
        except TimeoutError:
            message = "The tool took too long and was stopped."
            return "error", _error("timeout", message), audited, "timeout"
        except Exception as exc:
            # The model and the caller get no internals; the log gets all of them.
            logger.exception("tool %s raised", name)
            message = "The tool failed. Try again later."
            return "error", _error("internal_error", message), audited, type(exc).__name__
        content = output.model_dump(mode="json", exclude_none=True)
        return "ok", ToolResult(ok=True, content=content), audited, None


def _error(code: str, message: str) -> ToolResult:
    return ToolResult(ok=False, content={"error": code, "message": message})


def _auditable(arguments: Mapping[str, object]) -> Mapping[str, object]:
    """Arguments as they arrived, unless they are too large to be worth keeping."""
    try:
        size = len(json.dumps(arguments, default=str))
    except (TypeError, ValueError):
        return {"_unserializable": True}
    if size > _MAX_AUDITED_ARGUMENT_CHARS:
        return {"_truncated": True, "_chars": size}
    return dict(arguments)
