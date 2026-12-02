"""`python -m evals.retrieval`: measure retrieval, stage by stage.

Runs every query in queries.toml through four pipelines (vector only, keyword
only, hybrid, hybrid with reranking) against the seeded database and prints
quality and latency for each. This is an ablation: the difference between two
rows is what one stage is worth, and what it costs.

The table in the README is the output of this command. `--check` compares the
full pipeline against thresholds.toml and exits non-zero below them.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import statistics
import sys
import tomllib
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from seed.load import POLICIES, SeededTenant, build
from yatendi.application.retrieval.pipeline import RetrievalConfig
from yatendi.application.tracing import start_trace
from yatendi.bootstrap.container import build_services
from yatendi.bootstrap.settings import Settings
from yatendi.domain.catalog import Product
from yatendi.domain.knowledge import chunk_document
from yatendi.domain.retrieval import ALL_LANES, DocKind, Filters, Lane, SearchQuery

HERE = Path(__file__).parent
CLASSES = ("exact", "typo", "vague", "filtered", "policy")
PIPELINES = {
    "vector only": RetrievalConfig(lanes=frozenset({Lane.VECTOR}), rerank=False),
    "keyword only": RetrievalConfig(lanes=frozenset({Lane.LEXICAL}), rerank=False),
    "hybrid": RetrievalConfig(lanes=ALL_LANES, rerank=False),
    "hybrid + rerank": RetrievalConfig(lanes=ALL_LANES, rerank=True),
}
FULL = "hybrid + rerank"


@dataclass(frozen=True)
class Case:
    kind: str
    query: SearchQuery
    relevant: frozenset[str]


@dataclass
class Score:
    recall_at_5: float
    reciprocal_rank: float
    ndcg_at_10: float
    embed_ms: float
    search_ms: float
    rerank_ms: float


# --- turning the query file into cases with known right answers ------------------


def _matches(product: Product, want: dict[str, Any]) -> bool:
    return all(product.attributes.get(key) == value for key, value in want.items())


def _passes(product: Product, filters: Filters) -> bool:
    minimum = product.min_order_cases
    return (
        (filters.category is None or product.category == filters.category)
        and (
            filters.max_unit_price is None or product.unit_price(minimum) <= filters.max_unit_price
        )
        and (not filters.in_stock_only or any(v.stock_cases >= minimum for v in product.variants))
    )


def _typo(item_number: str, taken: set[str]) -> str:
    return next(
        item_number[:-1] + digit for digit in "0123456789" if item_number[:-1] + digit not in taken
    )


def load_cases(tenant: SeededTenant) -> list[Case]:
    taken = {product.item_number for product in tenant.products}
    cases = []
    for entry in tomllib.loads((HERE / "queries.toml").read_text())["query"]:
        kind, text = entry["class"], entry["text"]
        if kind == "policy":
            path = POLICIES / tenant.slug / f"{entry['doc']}.md"
            title = entry["doc"].replace("-", " ").capitalize()
            relevant = frozenset(
                f"doc:{entry['doc']}#{chunk.ordinal}"
                for chunk in chunk_document(title, path.read_text())
                if chunk.title.endswith(f"> {entry['section']}")
            )
            query = SearchQuery(text, DocKind.KNOWLEDGE, limit=10)
        else:
            raw = entry.get("filters", {})
            filters = Filters(
                category=raw.get("category"),
                max_unit_price=Decimal(str(raw["max_unit_price"]))
                if "max_unit_price" in raw
                else None,
                in_stock_only=raw.get("in_stock_only", False),
            )
            wants = entry.get("want_any") or [entry["want"]]
            products = [
                product
                for product in tenant.products
                if any(_matches(product, want) for want in wants) and _passes(product, filters)
            ]
            if "{item}" in text or "{typo}" in text:
                if len(products) != 1:
                    raise SystemExit(
                        f"{text!r}: `want` must describe one product, got {len(products)}"
                    )
                number = products[0].item_number
                text = text.format(item=number, typo=_typo(number, taken))
            relevant = frozenset(f"item:{product.item_number}" for product in products)
            query = SearchQuery(text, DocKind.PRODUCT, filters, limit=10)
        if not relevant:
            raise SystemExit(f"{entry['text']!r}: nothing in the seed matches; fix the query file")
        cases.append(Case(kind, query, relevant))
    return cases


# --- metrics -----------------------------------------------------------------------


def score(ranked: list[str], relevant: frozenset[str], stage_ms: dict[str, float]) -> Score:
    found = [ref in relevant for ref in ranked[:10]]
    # The positions, counted from 1, at which a relevant result came back.
    positions = [position for position, wanted in enumerate(found, start=1) if wanted]
    gain = sum(1 / math.log2(position + 1) for position in positions)
    ideal = sum(1 / math.log2(position + 1) for position in range(1, min(len(relevant), 10) + 1))
    return Score(
        recall_at_5=sum(found[:5]) / min(len(relevant), 5),
        reciprocal_rank=1 / positions[0] if positions else 0.0,
        ndcg_at_10=gain / ideal,
        embed_ms=stage_ms.get("retrieve.embed", 0.0),
        search_ms=stage_ms.get("retrieve.candidates", 0.0),
        rerank_ms=stage_ms.get("retrieve.rerank", 0.0),
    )


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


# --- running -----------------------------------------------------------------------


async def run() -> dict[str, list[tuple[Case, Score]]]:
    services = build_services(Settings())
    tenant = build(date.today())[0]
    cases = load_cases(tenant)
    who = tenant.owner()
    await services.db.open()
    try:
        async with services.db.transaction(who) as conn:
            indexed = await (await conn.execute("SELECT count(*) AS n FROM chunks")).fetchone()
        if not indexed or not indexed["n"]:
            raise SystemExit("the index is empty: run `make eval`, which migrates and seeds first")

        results: dict[str, list[tuple[Case, Score]]] = {}
        for name, config in PIPELINES.items():
            await services.retriever.search(who, cases[0].query, config)  # load the models
            scored = []
            for case in cases:
                with start_trace() as trace:
                    found = await services.retriever.search(who, case.query, config)
                stage_ms = {span.name: span.duration_ms for span in trace.spans}
                scored.append(
                    (case, score([p.ref for p in found.passages], case.relevant, stage_ms))
                )
            results[name] = scored
        return results
    finally:
        await services.db.close()


def report(results: dict[str, list[tuple[Case, Score]]]) -> str:
    total = len(next(iter(results.values())))
    lines = [
        f"{total} queries, {len(CLASSES)} classes. Quality is the mean over queries; "
        "latency is the median per query, in milliseconds.",
        "",
        "| pipeline | recall@5 | MRR | nDCG@10 | embed | search | rerank | total |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, scored in results.items():
        scores = [s for _, s in scored]
        stages = [
            statistics.median(s.embed_ms for s in scores),
            statistics.median(s.search_ms for s in scores),
            statistics.median(s.rerank_ms for s in scores),
            statistics.median(s.embed_ms + s.search_ms + s.rerank_ms for s in scores),
        ]
        lines.append(
            f"| {name} | {mean([s.recall_at_5 for s in scores]):.2f} "
            f"| {mean([s.reciprocal_rank for s in scores]):.2f} "
            f"| {mean([s.ndcg_at_10 for s in scores]):.2f} | "
            + " | ".join(f"{ms:.1f}" for ms in stages)
            + " |"
        )
    lines += ["", "recall@5 by query class:", "", "| pipeline | " + " | ".join(CLASSES) + " |"]
    lines.append("|---|" + "---:|" * len(CLASSES))
    for name, scored in results.items():
        per_class = [mean([s.recall_at_5 for c, s in scored if c.kind == kind]) for kind in CLASSES]
        lines.append(f"| {name} | " + " | ".join(f"{value:.2f}" for value in per_class) + " |")
    return "\n".join(lines)


def below_thresholds(results: dict[str, list[tuple[Case, Score]]]) -> list[str]:
    floors = tomllib.loads((HERE / "thresholds.toml").read_text())
    scored = results[FULL]
    measured = {
        "recall_at_5": mean([s.recall_at_5 for _, s in scored]),
        "mrr": mean([s.reciprocal_rank for _, s in scored]),
    }
    problems = [
        f"{metric} {measured[metric]:.2f} is below {floor}"
        for metric, floor in floors["overall"].items()
        if measured[metric] < floor
    ]
    for kind, floor in floors["recall_at_5_by_class"].items():
        value = mean([s.recall_at_5 for c, s in scored if c.kind == kind])
        if value < floor:
            problems.append(f"recall@5 for {kind} queries {value:.2f} is below {floor}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(prog="evals.retrieval", description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail below thresholds.toml")
    args = parser.parse_args()
    results = asyncio.run(run())
    print(report(results))
    if args.check:
        problems = below_thresholds(results)
        for problem in problems:
            print(f"FAIL: {problem}", file=sys.stderr)
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
