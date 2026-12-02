# 5. One tool registry for chat, MCP and A2A

Status: accepted

## Context

The same capabilities are offered three ways: to the language model in a chat
turn, to MCP clients, and to other agents over A2A. Three lists of tools drift
apart, and three places to check permissions means one of them is wrong.

Yatendi made this decision in production already: the tool its dashboard
copilot uses is the contract its MCP server publishes.

## Decision

A tool is declared once (`application/tools/registry.py`):

```python
Tool(
    name="get_order_status",
    description="...",
    input_model=OrderStatusInput,  # Pydantic, unknown fields are an error
    output_model=OrderView,
    scopes=frozenset({Scope.ORDERS_READ}),
    mutates=False,
    handler=get_order_status,  # (Principal, input) -> output
)
```

Three consumers read the registry:

| Consumer | What it takes |
| --- | --- |
| The chat turn | name, description and input schema, as the model's tool definitions |
| The MCP server | the same, plus the output schema and a read-only hint |
| The A2A agent card | one skill per tool, tagged with its scopes |

Every call from every door goes through `ToolRegistry.call`, which does the
same things in the same order:

1. Counts the call against the caller's budget.
2. Checks the tool exists and the caller's scopes cover it. One answer for both
   cases, so the reply does not confirm which tools exist.
3. Validates the arguments against the input model.
4. Runs the handler under a timeout, with the `Principal`.
5. Writes the audit entry: who, which tool, the arguments, the outcome, how
   long it took. If the entry cannot be written, the caller gets an error and
   not the result.

What a tool can never be given is an identity. The handler receives the
`Principal` from the registry, which received it from the door.

There is one tool that changes something, `place_order`, and it creates a
draft. Its quantities, stock and prices are checked in code against the
catalog, its input has no price field, and it requires an idempotency key.

## Consequences

- A new tool appears in all three doors. A fix to authorization or validation
  applies to all three.
- The three doors are thin. Each one authenticates, translates its protocol
  and calls the registry or the turn.
- The model never sees a tool its caller may not use, which also keeps the
  prompt shorter.
- The descriptions are written once, for a language model. MCP clients and
  agent cards show the same words.
- A2A exposes the tools as skills of one conversational agent. A calling agent
  sends a message and the model picks the tool. A caller that wants to pick the
  tool itself uses MCP.

## Revisit when

A door needs a tool the others must not have. That is a scope first. A second
registry only if scopes cannot express it.
