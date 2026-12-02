"""A chat model with no model in it.

A function decides each reply. Tests pass their own function to play the model
they need: one that asks for someone else's order, one that never stops calling
tools, one that obeys an instruction hidden in a document.

The default function routes by keyword and fills templates from tool results.
It is what answers when no model API key is configured, so that everything
around the model (identity, tools, isolation, storage, streaming, the three
doors) can be run end to end with no key and no network. It is a stand-in, not
an assistant: it answers nothing it was not written for.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from yatendi.application.ports.chat_model import ModelReply, SystemPrompt, ToolSpec
from yatendi.domain.conversation import Message, Text, ToolCall
from yatendi.domain.retrieval import item_references

Policy = Callable[[Sequence[ToolSpec], Sequence[Message]], ModelReply]

_ORDER_NUMBER = re.compile(r"\bSO-?\d{4,}\b", re.IGNORECASE)
_PRICE_LIMIT = re.compile(
    r"(?:under|below|less than)\s+\$?(\d*\.?\d+)\s*(cents?|¢)?", re.IGNORECASE
)
_SHIPPING = re.compile(
    r"\bship\w*\b.*?([\d,]+)\s+(units|cases)\s+of\s+(?:item\s+)?#?(\d{4})\b", re.IGNORECASE
)
_POLICY_WORDS = ("return", "refund", "damage", "deliver", "payment", "terms", "policy", "cutoff")


def say(text: str) -> ModelReply:
    return ModelReply((Text(text),), "end", model="scripted")


def call(name: str, arguments: dict[str, Any], call_id: str = "call_1") -> ModelReply:
    return ModelReply((ToolCall(call_id, name, arguments),), "tool_use", model="scripted")


class ScriptedModel:
    def __init__(self, policy: Policy | None = None) -> None:
        self._policy = policy or keyword_policy
        self.requests: list[tuple[SystemPrompt, Sequence[ToolSpec], Sequence[Message]]] = []
        """What the model was given on each call, for tests to look at."""

    async def reply(
        self,
        *,
        system: SystemPrompt,
        tools: Sequence[ToolSpec],
        messages: Sequence[Message],
        on_text: Callable[[str], Awaitable[None]] | None = None,
    ) -> ModelReply:
        self.requests.append((system, list(tools), list(messages)))
        reply = self._policy(tools, messages)
        if on_text is not None:
            for block in reply.content:
                if isinstance(block, Text):
                    for piece in re.findall(r"\S+\s*", block.text):
                        await on_text(piece)
        return reply


def keyword_policy(tools: Sequence[ToolSpec], messages: Sequence[Message]) -> ModelReply:
    last = messages[-1]
    if last.tool_outputs:
        asked = messages[-2].tool_calls[0].name
        return say(_describe(asked, json.loads(last.tool_outputs[0].content)))

    name, arguments = _route(last.text)
    if name not in {tool.name for tool in tools}:
        return say("That is not something this access lets me look up.")
    return call(name, arguments)


def _route(text: str) -> tuple[str, dict[str, Any]]:
    lowered = text.lower()
    if order := _ORDER_NUMBER.search(text):
        return "get_order_status", {"order_number": order.group().upper()}
    if quote := _SHIPPING.search(text):
        quantity = int(quote.group(1).replace(",", ""))
        return "quote_shipping", {"item": quote.group(3), quote.group(2).lower(): quantity}
    if "stock" in lowered and (items := item_references(text)):
        return "check_stock", {"item": items[0]}
    if "invoice" in lowered or "owe" in lowered:
        return "list_open_invoices", {}
    if "my orders" in lowered or "order history" in lowered:
        return "list_orders", {}
    if any(word in lowered for word in _POLICY_WORDS):
        return "search_policies", {"query": text}

    # The split the real model is asked for: words go in the query, numbers in the filters.
    arguments: dict[str, Any] = {"query": text}
    if limit := _PRICE_LIMIT.search(text):
        amount = float(limit.group(1))
        arguments["max_unit_price"] = str(amount / 100 if limit.group(2) else amount)
    if "in stock" in lowered:
        arguments["in_stock_only"] = True
    return "search_catalog", arguments


def _describe(tool: str, output: dict[str, Any]) -> str:
    if "error" in output:
        return f"I could not do that: {output['message']}"
    if tool == "search_catalog":
        lines = [
            f"{item['name']}: ${item['unit_price']} per unit, {item['cases_in_stock']} cases in "
            f"stock [{item['ref']}]"
            for item in output["results"][:3]
        ]
        return "\n".join(lines) or "Nothing in the catalog matches that."
    if tool == "search_policies":
        passages = output["passages"][:1]
        return (
            "\n".join(f"{p['text']} [{p['ref']}]" for p in passages) or "I found nothing on that."
        )
    if tool == "get_order_status":
        detail = {
            "confirmed": f", due to ship on {output.get('promised_ship_on')}",
            "shipped": (
                f" on {output.get('shipped_on')} with {output.get('carrier')}, "
                f"tracking {output.get('tracking_number')}"
            ),
            "delivered": f" on {output.get('delivered_on')}",
        }.get(output["status"], "")
        return (
            f"Order {output['order_number']} is {output['status']}{detail}. "
            f"Total ${output['total']}."
        )
    if tool == "check_stock":
        by_sku = ", ".join(
            f"{variant['sku']} {variant['cases_in_stock']}" for variant in output["variants"]
        )
        return (
            f"{output['name']} [{output['ref']}]. Cases in stock by SKU: {by_sku}. "
            f"{output['units_per_case']} units per case, minimum order "
            f"{output['min_order_cases']} cases, lead time {output['lead_time_days']} days."
        )
    if tool == "quote_shipping":
        return (
            f"Shipping {output['units']} units ({output['cases']} cases) of "
            f"#{output['item_number']} to {output['destination_postal_code']} costs "
            f"${output['shipping_cost']}. It ships in {output['ships_in_days']} days and "
            f"takes {output['transit_days']} more in transit."
        )
    if tool == "list_orders":
        lines = [
            f"{order['order_number']}: {order['status']}, placed on {order['placed_on']}, "
            f"${order['total']}"
            for order in output["orders"]
        ]
        return "\n".join(lines) or "There are no orders on this account."
    if tool == "list_open_invoices":
        lines = [
            f"{invoice['invoice_number']}: ${invoice['balance']} due on {invoice['due_on']}"
            + (f", {invoice['days_overdue']} days overdue" if invoice["days_overdue"] else "")
            for invoice in output["invoices"]
        ]
        if not lines:
            return "There are no open invoices on this account."
        return "\n".join([*lines, f"Open balance: ${output['total_balance']}."])
    return json.dumps(output, indent=1)
