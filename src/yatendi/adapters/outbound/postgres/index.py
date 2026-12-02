"""The search index in Postgres: three lanes, one query.

Read `_CANDIDATES` top to bottom; it is the retrieval design in one statement.

* `eligible` applies the structured filters (category, price, stock) to the
  transactional tables. Filters are not "retrieved": they are a WHERE clause.
* `exact`, `lexical` and `vector` each rank candidates their own way, under the
  same scope and the same filters.
* `fused` combines the three rankings with reciprocal rank fusion: a candidate
  scores 1 / (60 + rank) in each lane that found it. Ranks are comparable
  across lanes; raw scores (an edit distance, a text rank, a cosine) are not.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID

from yatendi.adapters.outbound.postgres.database import Database
from yatendi.application.ports.search_index import CandidateRequest
from yatendi.domain.identity import Principal
from yatendi.domain.knowledge import Chunk
from yatendi.domain.retrieval import Candidate, DocKind, Lane

RRF_K = 60
#: An explicit item number outranks similarity: its lane counts double.
EXACT_WEIGHT = 2.0

# Which chunks a lane may see. Tenant and agent are named here and enforced
# again by row-level security. `embedding_model` keeps vectors of different
# models apart.
_SCOPE = """
        c.tenant_id = %(tenant)s
    AND c.agent_id = %(agent)s
    AND c.embedding_model = %(model)s
    AND CASE WHEN %(products)s THEN c.product_id IN (SELECT id FROM eligible)
             ELSE c.source_id IS NOT NULL END
"""

# Built once, at import, from the constants above. No request data is ever
# formatted into this string: every value below is a bound parameter.
_CANDIDATES = f"""
WITH eligible AS (
    SELECT p.id
    FROM products p
    WHERE p.tenant_id = %(tenant)s
      AND p.active
      AND (%(category)s::text IS NULL OR p.category = %(category)s)
      AND (%(max_unit_price)s::numeric IS NULL
           OR (SELECT b.case_price FROM price_breaks b
               WHERE b.product_id = p.id ORDER BY b.min_cases LIMIT 1) / p.units_per_case
              <= %(max_unit_price)s)
      AND (NOT %(in_stock_only)s
           OR EXISTS (SELECT 1 FROM variants v
                      WHERE v.product_id = p.id AND v.stock_cases >= p.min_order_cases))
),
exact AS (  -- an item number, right or one character off
    SELECT c.id,
           row_number() OVER (ORDER BY min(levenshtein(p.item_number, ref.number)),
                                       p.item_number) AS rank
    FROM unnest(%(references)s::text[]) AS ref(number)
    JOIN products p ON p.tenant_id = %(tenant)s
                   AND levenshtein(p.item_number, ref.number) <= 1
    JOIN chunks c ON c.product_id = p.id
    WHERE %(use_exact)s AND {_SCOPE}
    GROUP BY c.id, p.item_number
),
lexical AS (  -- full-text search; any of the words may match, more is better
    SELECT c.id,
           row_number() OVER (ORDER BY ts_rank_cd(c.fts, q.tsq) DESC, c.id) AS rank
    FROM chunks c,
         (SELECT replace(plainto_tsquery('english', %(text)s)::text, '&', '|')::tsquery AS tsq) q
    WHERE %(use_lexical)s AND c.fts @@ q.tsq AND {_SCOPE}
    ORDER BY ts_rank_cd(c.fts, q.tsq) DESC, c.id
    LIMIT %(pool)s
),
vector AS (  -- nearest neighbours by cosine distance
    SELECT nearest.id, row_number() OVER (ORDER BY nearest.distance, nearest.id) AS rank
    FROM (
        SELECT c.id, c.embedding <=> %(embedding)s::vector AS distance
        FROM chunks c
        WHERE %(use_vector)s AND {_SCOPE}
        ORDER BY c.embedding <=> %(embedding)s::vector
        LIMIT %(pool)s
    ) nearest
),
fused AS (
    SELECT id,
           sum(weight / (%(rrf_k)s + rank)) AS score,
           array_agg(lane ORDER BY lane) AS lanes
    FROM (
        SELECT id, rank, 'exact' AS lane, %(exact_weight)s::float8 AS weight FROM exact
        UNION ALL SELECT id, rank, 'lexical', 1.0 FROM lexical
        UNION ALL SELECT id, rank, 'vector', 1.0 FROM vector
    ) lanes
    GROUP BY id
)
SELECT c.id, c.title, c.content, c.product_id, f.score, f.lanes,
       CASE WHEN c.product_id IS NOT NULL THEN 'item:' || p.item_number
            ELSE 'doc:' || s.slug || '#' || c.ordinal END AS ref
FROM fused f
JOIN chunks c ON c.id = f.id
LEFT JOIN products p ON p.id = c.product_id
LEFT JOIN sources s ON s.id = c.source_id
ORDER BY f.score DESC, c.id
LIMIT %(pool)s
"""  # noqa: S608 - see the comment above: constants only

_UPSERT_PRODUCT = """
INSERT INTO chunks (tenant_id, agent_id, product_id, title, content, content_hash,
                    embedding, embedding_model)
VALUES (%s, %s, %s, %s, %s, %s, %s::vector, %s)
ON CONFLICT (product_id, embedding_model) WHERE product_id IS NOT NULL
DO UPDATE SET title = EXCLUDED.title, content = EXCLUDED.content,
              content_hash = EXCLUDED.content_hash, embedding = EXCLUDED.embedding
"""

_INSERT_SOURCE_CHUNK = """
INSERT INTO chunks (tenant_id, agent_id, source_id, ordinal, title, content, content_hash,
                    embedding, embedding_model)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, %s)
"""


def vector_literal(values: Sequence[float]) -> str:
    return "[" + ",".join(f"{value:.7g}" for value in values) + "]"


class PostgresSearchIndex:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def candidates(self, principal: Principal, request: CandidateRequest) -> list[Candidate]:
        query, lanes = request.query, request.lanes
        params: dict[str, Any] = {
            "tenant": principal.tenant_id,
            "agent": principal.agent_id,
            "model": request.embedding_model,
            "products": query.kind is DocKind.PRODUCT,
            "category": query.filters.category,
            "max_unit_price": query.filters.max_unit_price,
            "in_stock_only": query.filters.in_stock_only,
            "text": query.text,
            "references": list(request.references),
            "embedding": vector_literal(request.embedding) if request.embedding else None,
            "use_exact": Lane.EXACT in lanes and bool(request.references),
            "use_lexical": Lane.LEXICAL in lanes,
            "use_vector": Lane.VECTOR in lanes and request.embedding is not None,
            "pool": request.pool,
            "rrf_k": RRF_K,
            "exact_weight": EXACT_WEIGHT,
        }
        async with self._db.transaction(principal) as conn:
            # An approximate index applies WHERE after it has picked its
            # neighbours, so a selective filter (one tenant among many) can
            # leave far fewer rows than asked for. For small tenants the
            # planner avoids the vector index altogether (migration 0004); if
            # it does use it, iterative scan keeps reading until the limit is
            # met. `relaxed_order` measured better recall than `strict_order`,
            # and the lane sorts by distance again anyway. See docs/adr/0003.
            await conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            rows = await (await conn.execute(_CANDIDATES, params)).fetchall()
        return [
            Candidate(
                chunk_id=row["id"],
                ref=row["ref"],
                title=row["title"],
                content=row["content"],
                product_id=row["product_id"],
                score=float(row["score"]),
                lanes=frozenset(Lane(lane) for lane in row["lanes"]),
            )
            for row in rows
        ]

    # --- writing ---------------------------------------------------------------

    async def product_hashes(self, principal: Principal, model: str) -> dict[UUID, str]:
        query = (
            "SELECT product_id, content_hash FROM chunks"
            " WHERE tenant_id = %s AND agent_id = %s AND embedding_model = %s"
            " AND product_id IS NOT NULL"
        )
        async with self._db.transaction(principal) as conn:
            rows = await (
                await conn.execute(query, (principal.tenant_id, principal.agent_id, model))
            ).fetchall()
        return {row["product_id"]: row["content_hash"] for row in rows}

    async def put_products(
        self,
        principal: Principal,
        model: str,
        documents: Mapping[UUID, tuple[Chunk, Sequence[float]]],
        keep: Sequence[UUID],
    ) -> None:
        tenant, agent = principal.tenant_id, principal.agent_id
        async with self._db.transaction(principal) as conn, conn.cursor() as cursor:
            await cursor.executemany(
                _UPSERT_PRODUCT,
                [
                    (tenant, agent, product_id, chunk.title, chunk.content, chunk.content_hash,
                     vector_literal(vector), model)
                    for product_id, (chunk, vector) in documents.items()
                ],
            )  # fmt: skip
            await cursor.execute(
                "DELETE FROM chunks WHERE tenant_id = %s AND agent_id = %s"
                " AND embedding_model = %s AND product_id IS NOT NULL"
                " AND NOT (product_id = ANY(%s::uuid[]))",
                (tenant, agent, model, list(keep)),
            )

    async def put_source(
        self,
        principal: Principal,
        model: str,
        source_id: UUID,
        chunks: Sequence[tuple[Chunk, Sequence[float]]],
    ) -> None:
        tenant, agent = principal.tenant_id, principal.agent_id
        async with self._db.transaction(principal) as conn, conn.cursor() as cursor:
            await cursor.execute(
                "DELETE FROM chunks WHERE source_id = %s AND embedding_model = %s",
                (source_id, model),
            )
            await cursor.executemany(
                _INSERT_SOURCE_CHUNK,
                [
                    (tenant, agent, source_id, chunk.ordinal, chunk.title, chunk.content,
                     chunk.content_hash, vector_literal(vector), model)
                    for chunk, vector in chunks
                ],
            )  # fmt: skip
