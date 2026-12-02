# yatendi-agent-core

Yatendi is my product: an AI agent that answers the customers of small
businesses over WhatsApp, books appointments and takes orders. It runs in
production, in TypeScript on AWS serverless.

This repository is the core of that agent rebuilt in Python as one small
vertical slice, plus the retrieval layer that production has not needed yet.
[What is production and what is new](#what-runs-in-production-and-what-is-new-here)
is listed below.

## The problem

A small business loses customers when nobody answers in time. An agent that
answers for it does two jobs, and they fail in different ways.

- **The customer's account.** "Where is my order?" "Which invoices are open?"
  These are tool calls against business data. The failure is showing one
  customer another customer's data.
- **The catalog and the policies.** "Something for hot drinks, under 20 cents,
  in stock." This is retrieval. The failure is a confident wrong answer: the
  wrong item, or yesterday's price.

In production the knowledge of one small business fits in the prompt, so it
all goes there. This repository builds the next step, for a catalog that does
not fit: an invented wholesaler of food-service packaging with hundreds of
near-identical items, price breaks, stock per variant and policy documents.

## How it is built

One core, three doors. Chat, MCP and A2A are transports. Each one
authenticates the caller, builds a `Principal`, and calls the same use cases
through the same tool registry.

```
   chat HTTP          MCP            A2A          inbound adapters
       └───────────────┼──────────────┘           authenticate -> Principal
                       ▼
   agent turn · tool registry · retrieval · ingestion        application
                       ▼
   catalog · orders · identity · shipping                    domain, no I/O
                       ▲
   Postgres + pgvector · Claude · embeddings · reranker      outbound adapters,
                                                             behind ports
```

## Run it

```bash
make up     # Postgres + pgvector, migrations, seed, API on :8080, ingestion worker
```

Needs Docker and no API key. Without `ANTHROPIC_API_KEY`, a scripted stand-in
picks the tool with regular expressions, so all three doors work end to end.
It is not a language model. With a key in `.env`, the turn runs on Claude.

**Chat, as a signed-in customer**

```bash
TOKEN=$(docker compose run --rm setup python -m yatendi session \
  --tenant example-packaging --account AC-1001)
CONV=$(curl -s -X POST localhost:8080/v1/conversations -H "Authorization: Bearer $TOKEN" \
  | python3 -c 'import json, sys; print(json.load(sys.stdin)["conversation_id"])')
curl -s localhost:8080/v1/conversations/$CONV/turns \
  -H "Authorization: Bearer $TOKEN" -H "Idempotency-Key: demo-0001" \
  -H "Content-Type: application/json" \
  -d '{"message": "paper hot cups under 20 cents that are in stock"}'
```

**MCP, with an API key.** `SO-100489` is an order of another account.

```bash
KEY=$(docker compose run --rm setup python -m yatendi keys create \
  --tenant example-packaging --account AC-1001 --scopes customer)
curl -s localhost:8080/mcp -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" -H "Accept: application/json, text/event-stream" \
  -d '{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params":
       {"name": "get_order_status", "arguments": {"order_number": "SO-100489"}}}'
# ... "isError": true ... "No order SO-100489 on this account."
```

**A2A, as another company's purchasing agent** (needs [uv](https://docs.astral.sh/uv/))

```bash
make a2a-demo
```

```
> Is item #1106 in stock?
12 oz Compostable Ripple-Wall Paper Hot Cup [item:1106]. Cases in stock by SKU: 1106-BK 118, 1106-KR 171, 1106-WH 187. 500 units per case, minimum order 2 cases, lead time 2 days.

> What does it cost to ship 2,000 units of #1106?
Shipping 2000 units (4 cases) of #1106 to 97209 costs $217.28. It ships in 2 days and takes 6 more in transit.
```

The HTTP contract is at `localhost:8080/docs`. The agent card is at
`localhost:8080/.well-known/agent-card.json`.

## Decisions

One page each in [`docs/adr`](docs/adr): what it costs and when to revisit it.

| Decision | Why |
| --- | --- |
| Identity comes from the credential, never from the message or the model | No tool has an argument that names an account. Asking for someone else's order returns "not found". [ADR 4](docs/adr/0004-isolation-with-row-level-security.md) |
| Isolation is enforced twice: in the query, and by row-level security | A query that forgets its filter returns zero rows, not another customer's. [ADR 4](docs/adr/0004-isolation-with-row-level-security.md) |
| One tool registry feeds chat, MCP and A2A | The three cannot drift. A call is authorized, validated, timed and audited in one place. [ADR 5](docs/adr/0005-one-tool-registry.md) |
| Hybrid retrieval: exact, keyword and vector, fused in one SQL statement | An item number needs an exact match. A vague description needs vectors. Neither covers the other. [ADR 3](docs/adr/0003-hybrid-retrieval.md) |
| Filters run in SQL. Price and stock are read live, never from the index | "Under 20 cents, in stock" is a `WHERE` clause. A price inside an embedding is a stale answer that looks right. [ADR 3](docs/adr/0003-hybrid-retrieval.md) |
| Postgres for data, vectors, full text and the queue | One system to run and one place for isolation. The signals for leaving it are written down. [ADR 2](docs/adr/0002-postgres-for-everything.md) |
| No agent framework and no ORM | The loop is thirty lines and the search query is the product. Both have to be readable. [ADR 6](docs/adr/0006-no-agent-framework.md) |
| Layers with imports checked in CI | The three doors, the model, the embedder and the reranker are adapters. Tests run with no key and no network. [ADR 1](docs/adr/0001-layers-checked-in-ci.md) |

The model is never trusted with an action. The one tool that writes creates a
draft order, checked in code against the catalog, with an idempotency key.

## Measured

`make eval` runs 44 queries in five classes through four pipelines, on the
seeded catalog with the real local models. These tables are its output.
Quality is the mean over queries. Latency is the median in milliseconds, on a
CPU.

| pipeline | recall@5 | MRR | nDCG@10 | embed | search | rerank | total |
|---|---:|---:|---:|---:|---:|---:|---:|
| vector only | 0.59 | 0.55 | 0.57 | 6.6 | 4.0 | 0.0 | 11.0 |
| keyword only | 0.60 | 0.60 | 0.62 | 0.0 | 2.3 | 0.0 | 2.3 |
| hybrid | 0.84 | 0.78 | 0.80 | 7.2 | 4.8 | 0.0 | 11.5 |
| hybrid + rerank | 0.89 | 0.82 | 0.85 | 11.6 | 5.2 | 254.7 | 273.3 |

recall@5 by query class:

| pipeline | exact | typo | vague | filtered | policy |
|---|---:|---:|---:|---:|---:|
| vector only | 0.12 | 0.00 | 0.71 | 0.78 | 1.00 |
| keyword only | 0.88 | 0.00 | 0.33 | 0.82 | 0.90 |
| hybrid | 0.88 | 1.00 | 0.58 | 0.84 | 1.00 |
| hybrid + rerank | 1.00 | 1.00 | 0.78 | 0.75 | 1.00 |

- Vector search alone cannot find an item number. Keyword search alone cannot
  find a mistyped one. Hybrid finds both.
- Reranking helps vague descriptions (0.58 to 0.78), hurts filtered queries
  (0.84 to 0.75) and costs 250 to 300 ms. It is a setting.
- CI fails if any class drops below its floor in
  [`thresholds.toml`](evals/retrieval/thresholds.toml).

Isolation is tested by attack
([`test_isolation.py`](tests/integration/test_isolation.py)): one customer asks
for another's order through each door, a query runs with no filter at all, and
the application role tries to switch row-level security off.

## What runs in production and what is new here

| | Yatendi in production | This repository |
| --- | --- | --- |
| Stack | TypeScript, Node 20, AWS Lambda, DynamoDB | Python 3.12+, FastAPI, Postgres |
| Customers | Real businesses, over WhatsApp | None. Invented data |
| Layering | Hexagonal: domain, ports, agent core | The same, with imports checked in CI |
| MCP server | Yes. Streamable HTTP, stateless, API keys with scopes, written by hand to fit Lambda | The same design on the official Python SDK |
| Business knowledge | The whole text goes into the system prompt, behind a `KnowledgeStore` port left ready for a retrieval adapter | That port with two adapters: the prompt one, and retrieval |
| Embeddings, pgvector, hybrid search, reranking | No | Yes |
| A2A | No | Yes |

## Not built

- **A budget on model spend.** The per-caller rate limit counts tool calls,
  not turns.
- **OAuth for MCP.** Both protocol doors take API keys with scopes.
- **A2A tasks, streaming and push.** The agent answers a message with a message.
- **A circuit breaker** around the model provider. There are timeouts and
  bounded retries.
- **OpenTelemetry.** A trace is one structured log line per turn.
- **The rest of the product**: the WhatsApp channel, the dashboard, billing,
  voice, and any deployment beyond `docker compose`.

## Layout and checks

```
src/yatendi/   domain · application · adapters/inbound · adapters/outbound · bootstrap
migrations/    plain SQL, including the row-level security policies
seed/          the example business: catalog, accounts, orders, policy documents
evals/         the retrieval ablation and a filtered vector search benchmark
tests/         unit · contract · integration on a real Postgres · end to end through each door
examples/      an A2A client
```

```bash
make ci      # ruff, mypy --strict, import-linter and the tests. No API key, no model download.
make eval    # the tables above
```
