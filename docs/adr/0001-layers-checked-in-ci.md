# 1. Hexagonal layers, with the imports checked in CI

Status: accepted

## Context

The same agent has to be reachable through three protocols (chat over HTTP,
MCP, A2A), and three of the things it depends on are bought and will change:
the language model, the embedding model and the reranker. Yatendi in production
has this shape already, in TypeScript: a domain package with no dependencies, a
ports package, and an agent core that depends only on those two.

A layering rule that is only written down is broken by the third commit.

## Decision

Four layers. Imports point inward only.

```
bootstrap  ->  adapters  ->  application  ->  domain
```

- `domain`: entities and rules. Standard library only, no I/O.
- `application`: the use cases (the agent turn, retrieval, ingestion, the tool
  registry) and the ports they need, written as `Protocol` classes.
- `adapters/inbound`: chat HTTP, MCP, A2A. Each authenticates in its own way,
  builds a `Principal` and calls a use case.
- `adapters/outbound`: Postgres, the model, embeddings, the reranker, page
  fetching, logs.
- `bootstrap`: settings, the command line and the composition root, the one
  place that knows ports and adapters at the same time.

What enforces it:

| Rule | Check |
| --- | --- |
| Imports point inward | `import-linter`, two contracts, in CI |
| The domain imports only the standard library | `tests/unit/test_architecture.py` |
| Types are honest | `mypy --strict` |
| A stand-in behaves like the adapter it replaces | `tests/contract`: the same assertions against the stand-in and the real embedder and reranker |

What costs money or needs the network has a deterministic stand-in: the model,
the embedder, the reranker and the page fetcher. The database is never one of
them. Tests run on a real Postgres with pgvector, because the SQL and the
row-level security policies are the thing under test.

## Consequences

- A fourth door, or another model vendor, is one new adapter. The A2A door is
  one module. Adding it changed two things inward: the tool registry gained an
  accessor and one function of the turn became public.
- The default test run needs no API key and no network. The tests that load
  the real models run in the CI job that measures retrieval, and the one that
  calls the model API runs only with a key.
- More files and one more hop than a FastAPI app with SQL in its handlers.
- Repositories sit behind ports although each has a single implementation.
  That is the price of the rule that the application layer imports no adapter.

## Revisit when

A rule keeps being worked around. That means a boundary is in the wrong place,
and the answer is to move it, not to add an exception.
