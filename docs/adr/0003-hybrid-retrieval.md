# 3. Hybrid retrieval, filters in SQL, volatile facts read live

Status: accepted

## Context

A customer finds a product in one of three ways, and no single search method
covers all of them.

- **By number**: "#4127", or "4128" by mistake. An embedding cannot read a
  number, and a wrong digit shares no word with the right item.
- **By description**: "something to carry four coffees". Few of those words
  are on the product page.
- **By constraint**: "under 20 cents, in stock". This is not a relevance
  question. It is a condition on data that changes all day.

The catalog also holds hundreds of variants that are nearly the same item.

## Decision

**Three lanes, one SQL statement** (`adapters/outbound/postgres/index.py`).

| Lane | Finds | How |
| --- | --- | --- |
| exact | an item number, right or one character off | `levenshtein() <= 1` |
| lexical | the words | Postgres full text, any word may match |
| vector | the meaning | pgvector, cosine distance |

The three share one `WHERE` and are fused by reciprocal rank inside the query:
a candidate scores `1 / (60 + rank)` in each lane that found it. Ranks are
comparable across lanes. Raw scores (an edit distance, a text rank, a cosine)
are not. The exact lane counts double: a number is a statement of which item is
meant.

**Filters are a `WHERE` clause, not something to retrieve.** Category, maximum
unit price and "in stock" are typed arguments of the `search_catalog` tool. The
model fills them in when it calls the tool, and the database applies them
against the live tables before anything is ranked. An item number is found by a
regular expression before any model is involved.

**One document per product, not per variant.** Near-duplicates are removed at
the source. Variants are resolved afterwards with SQL.

**Volatile facts are never indexed.** A chunk says what a product is. Price and
stock are read from the transactional tables, in one batched query, when the
answer is built. A test changes a price and searches again without reindexing.

**A cross-encoder reranks the head of the list**, behind its own port, and
`RERANKER=none` switches it off. Candidates found by the exact lane are pinned
ahead of it: the reranker cannot know that 4128 was a typo for 4127.

**Stages degrade and say so.** Without the embedder the exact and lexical lanes
still answer. Without the reranker the fused order is used. Each degradation is
recorded in the trace and returned with the result.

## What was measured

### What each stage is worth

`make eval`: 44 queries in five classes, against the seeded catalog, with the
real local models, on a CPU. Quality is the mean over queries; latency is the
median per query, in milliseconds.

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

- Vector search alone does not find an item number. Keyword search alone does
  not find a mistyped one. Hybrid finds both.
- Reranking lifts vague descriptions from 0.58 to 0.78, and lowers filtered
  queries from 0.84 to 0.75. The filter has already selected the candidates;
  among them the cross-encoder reorders by text alone and sometimes drops the
  wanted item out of the top five.
- Reranking is more than 90% of the retrieval latency: 250 to 300 ms across
  runs.

The quality numbers were identical on every run. The latencies were not.

### A tenant filter on an approximate index

An HNSW index picks its neighbours first and applies `WHERE` afterwards. With
one tenant among a hundred, most of what it picked is thrown away.
`make bench-filter`: 50,000 vectors of 64 dimensions, 100 tenants, top 10,
40 queries.

| strategy | recall@10 | rows returned | median ms |
|---|---:|---:|---:|
| HNSW, defaults (ef_search 40) | 0.05 | 0.5 of 10 | 0.7 |
| HNSW, ef_search 400 | 0.34 | 3.4 of 10 | 3.4 |
| HNSW, iterative scan, strict order | 0.77 | 10.0 of 10 | 8.9 |
| HNSW, iterative scan, relaxed order | 0.95 | 10.0 of 10 | 8.7 |
| Partial HNSW index per tenant | 1.00 | 10.0 of 10 | 0.3 |
| No vector index: B-tree on tenant, exact sort | 1.00 | 10.0 of 10 | 0.4 |

The HNSW graph is built with random levels, so these numbers move by a few
hundredths between runs. The order of the strategies does not.

What was chosen:

- A B-tree on `(tenant_id, agent_id, embedding_model)`, migration 0004. For a
  tenant with a few hundred chunks, sorting its rows by exact distance has
  full recall and was 0.1 ms behind the fastest option.
- The search transaction sets `hnsw.iterative_scan = relaxed_order`, for the
  tenants large enough that the planner prefers the vector index.
- A partial index per tenant was the fastest and is not used. It is one index
  to create and maintain for every tenant.

## Consequences

- The right pipeline depends on the query class, and the numbers show it. The
  reranker is a setting, and CI holds a floor for every
  class (`evals/retrieval/thresholds.toml`), so a change that trades one class
  for another fails the build.
- The eval set is small and written by the author of the system. It measures
  what each stage contributes on this catalog. It does not predict quality on
  another one.
- Item numbers are assumed to be four digits, in one regular expression.

## Revisit when

- The reranker runs on a GPU or behind an API. Its latency changes by an order
  of magnitude and so does the trade.
- Filtered queries matter more than vague ones for a business: turn the
  reranker off for searches that carry filters.
- Tenants grow past what an exact sort handles: partition `chunks` by tenant,
  or build partial indexes for the largest.
