# 2. Postgres for data, vectors, full text and the queue

Status: accepted

## Context

The service needs five kinds of storage: transactional data (catalog, stock,
orders, invoices, conversations), a vector index, a keyword index, a job queue
for ingestion, and small counters. Each has a dedicated product.

## Decision

One Postgres (18, with pgvector 0.8) holds all of it.

| Need | How |
| --- | --- |
| Vectors | `chunks.embedding vector(384)`, HNSW index, cosine distance |
| Keywords | a generated `tsvector` column with a GIN index |
| Mistyped item numbers | `levenshtein()` from `fuzzystrmatch` |
| Queue | a `jobs` table claimed with `FOR UPDATE SKIP LOCKED` |
| One turn per conversation | a lease on the conversation's row, with an expiry |
| Rate limit | one row per caller in an `UNLOGGED` table |

SQL is written by hand and there is no ORM. The retrieval query is the product,
and it should be readable as one statement (`adapters/outbound/postgres/index.py`).

Why one system:

- Search filters join the live tables. "In stock" and "under 20 cents" are a
  `WHERE` clause against current stock and prices, in the same statement that
  ranks the candidates.
- Isolation lives in one place. The same row-level security covers the facts
  and the index built from them (ADR 4).
- Enqueueing a job commits or rolls back together with the row it is about.
- One thing to run, back up and monitor.

The index is derived data: `chunks` can be emptied and rebuilt from `products`
and `sources`. Each chunk stores the hash of its content and the model that
embedded it, so reindexing skips what did not change, and a new embedding model
is indexed next to the old one before queries switch over.

## Consequences

- The vector index shares memory and CPU with the transactional load.
- An approximate index and a selective filter do not mix well by default. That
  was measured, and the answer is in ADR 3.
- A queue in a table is polled. Workers sleep between empty polls.

## Revisit when

Leaving Postgres for any of these is a decision for a measurement to make.

| Not built | The signal to build it |
| --- | --- |
| A dedicated vector database | The index no longer fits in the primary's memory, or search latency dominates the turn |
| Partitioning `chunks` by tenant | Recall under the tenant filter drops in the eval as tenants grow |
| An external queue | The queue competes with transactional traffic |
| A response cache | The traces show repeated questions with a relevant cost |
| Read replicas for retrieval | Retrieval reads contend with writes on the primary |
