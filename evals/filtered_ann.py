"""`python -m evals.filtered_ann`: what a tenant filter does to an approximate index.

An HNSW index picks its nearest neighbours first and applies WHERE afterwards.
When the filter keeps 1% of the rows (one tenant among a hundred), most of what
the index picked is thrown away and the query comes back short. pgvector offers
several ways around that. This script measures them on synthetic data instead
of guessing; docs/adr/0003 records the numbers and the choice.

It works in a scratch schema on the owner connection and drops it at the end.
"""

from __future__ import annotations

import os
import random
import statistics
import sys
import time
from typing import Any

import psycopg

ROWS, TENANTS, DIMENSIONS, QUERIES, K = 50_000, 100, 64, 40, 10

SETUP = f"""
DROP SCHEMA IF EXISTS ann_bench CASCADE;
CREATE SCHEMA ann_bench;
SET search_path = ann_bench, public;
SELECT setseed(0.42);
CREATE TABLE items AS
SELECT n AS id,
       n % {TENANTS} AS tenant,
       (SELECT array_agg(random() - 0.5) FROM generate_series(1, {DIMENSIONS}) WHERE n > 0)::vector({DIMENSIONS})
           AS embedding
FROM generate_series(1, {ROWS}) AS n;
CREATE INDEX items_hnsw ON items USING hnsw (embedding vector_cosine_ops);
ANALYZE items;
"""

NEAREST = "SELECT id FROM items WHERE tenant = %s ORDER BY embedding <=> %s::vector LIMIT %s"


def literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{x:.5f}" for x in vector) + "]"


def measure(
    conn: psycopg.Connection[Any], queries: list[tuple[int, str]], truth: list[set[int]]
) -> str:
    recalls, returned, millis = [], [], []
    for (tenant, vector), expected in zip(queries, truth, strict=True):
        started = time.perf_counter()
        ids = {row[0] for row in conn.execute(NEAREST, (tenant, vector, K))}
        millis.append((time.perf_counter() - started) * 1000)
        recalls.append(len(ids & expected) / K)
        returned.append(len(ids))
    return (
        f"{statistics.mean(recalls):.2f} | {statistics.mean(returned):.1f} of {K} "
        f"| {statistics.median(millis):.1f}"
    )


def main() -> int:
    url = os.environ.get("ADMIN_DATABASE_URL")
    if not url:
        print("needs ADMIN_DATABASE_URL", file=sys.stderr)
        return 2
    rng = random.Random(42)
    tenants = rng.sample(range(TENANTS), 4)
    queries = [
        (rng.choice(tenants), literal([rng.random() - 0.5 for _ in range(DIMENSIONS)]))
        for _ in range(QUERIES)
    ]
    rows = []
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(SETUP)
        # Ground truth: no index, every row of the tenant compared.
        conn.execute("SET enable_indexscan = off; SET enable_bitmapscan = off")
        truth = [{r[0] for r in conn.execute(NEAREST, (t, v, K))} for t, v in queries]
        conn.execute("RESET enable_indexscan; RESET enable_bitmapscan; SET enable_seqscan = off")

        rows.append(("HNSW, defaults (ef_search 40)", measure(conn, queries, truth)))
        conn.execute("SET hnsw.ef_search = 400")
        rows.append(("HNSW, ef_search 400", measure(conn, queries, truth)))
        conn.execute("RESET hnsw.ef_search; SET hnsw.iterative_scan = strict_order")
        rows.append(("HNSW, iterative scan, strict order", measure(conn, queries, truth)))
        conn.execute("SET hnsw.iterative_scan = relaxed_order")
        rows.append(("HNSW, iterative scan, relaxed order", measure(conn, queries, truth)))
        conn.execute("RESET hnsw.iterative_scan; DROP INDEX items_hnsw")

        for tenant in tenants:  # one small index per tenant
            conn.execute(
                f"CREATE INDEX ON items USING hnsw (embedding vector_cosine_ops) WHERE tenant = {int(tenant)}"
            )
        rows.append(("Partial HNSW index per tenant", measure(conn, queries, truth)))

        conn.execute("CREATE INDEX ON items (tenant); RESET enable_seqscan")
        conn.execute("DROP SCHEMA ann_bench CASCADE; CREATE SCHEMA ann_bench")
        conn.execute(
            SETUP.replace(
                "CREATE INDEX items_hnsw", "CREATE INDEX items_tenant ON items (tenant); --"
            )
        )
        rows.append(
            ("No vector index: B-tree on tenant, exact sort", measure(conn, queries, truth))
        )
        conn.execute("DROP SCHEMA ann_bench CASCADE")

    print(
        f"{ROWS:,} vectors of {DIMENSIONS} dimensions, {TENANTS} tenants "
        f"({ROWS // TENANTS} rows each), top {K}, {QUERIES} queries.\n"
    )
    print("| strategy | recall@10 | rows returned | median ms |")
    print("|---|---:|---:|---:|")
    for name, result in rows:
        print(f"| {name} | {result} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
