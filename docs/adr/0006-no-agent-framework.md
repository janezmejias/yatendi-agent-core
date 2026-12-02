# 6. No agent framework

Status: accepted

## Context

An agent turn is a loop: call the model, run the tools it asks for, give the
results back, stop when it answers. Frameworks offer that loop ready-made,
together with memory, retrievers and tool abstractions.

In this service the loop is where the guarantees live: who the caller is, which
tools exist for them, what happens on a retry, what is stored, when to stop.
Those have to be readable and testable, and they are what a reviewer will ask
about.

## Decision

The turn is written by hand in one module, `application/agent/turn.py`. The
loop itself is about thirty lines, in `Agent._converse`.

What the module guarantees around the loop:

- **One turn at a time per conversation.** A lease on the conversation's row.
  It expires on its own if the process dies.
- **A retried turn returns the stored answer.** The caller sends an idempotency
  key. The same key with a different message is refused.
- **A failed turn stores nothing.** The history never holds a tool call without
  its result, and a retry starts clean.
- **Bounded work.** A cap on model calls per turn, a timeout per tool, and a
  deadline shorter than the lease. When the steps run out, the pending tool
  calls are not executed.
- **No state in the process.** Conversations live in Postgres, so any instance
  can serve any turn.
- **Retrieved text is data.** A document that says "ignore the above" changes
  nothing that matters: authorization does not depend on what the model
  decides (ADR 4).
- **Citations are checked.** A reference in the answer that no tool returned in
  this conversation is reported separately in the result.

The model sits behind a port, `ChatModel`, that speaks in provider-neutral
blocks (text, tool call, tool output). Two adapters implement it:

- `AnthropicModel`, on the official SDK: streamed, with adaptive thinking and
  the stable prefix (tool definitions and system prompt) marked for the prompt
  cache.
- `ScriptedModel`, a deterministic stand-in that routes a message to a tool
  with regular expressions. It lets the service run end to end with no API key.
  It is not a language model, and the turn's response names the model that
  answered.

The protocols are a different matter. MCP and A2A are spoken through their
official SDKs, because reimplementing a published protocol is code with no
upside.

## Consequences

- Every guarantee above has a test that drives the loop with a scripted model:
  `tests/integration/test_agent_turn.py`.
- Nothing is hidden. One trace per turn has a span for each model call and each
  tool with its duration, and each model call with its tokens and cost.
- What a framework would have given for free was written here: the conversion
  between the neutral blocks and the provider's format (about two hundred
  lines), and the history window.
- A second model vendor is a second adapter of about that size.

## Revisit when

The agent needs something that is expensive to write and maintain well:
long-running tasks that survive restarts, several agents handing work to each
other, human approval steps in the middle of a turn. Then the choice is between
a framework and a workflow engine, with these guarantees as the acceptance
tests.
