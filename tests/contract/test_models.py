"""One set of expectations, run against the test double and against the real model.

A double that passes tests the real adapter would fail is worse than no double.
These tests are the contract both must honour. The real models are marked
`models` (they download on first use) and run in CI's retrieval job.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from yatendi.adapters.outbound.embeddings.hashing import HashingEmbedder
from yatendi.adapters.outbound.embeddings.local import LocalEmbedder
from yatendi.adapters.outbound.rerank.cross_encoder import CrossEncoderReranker
from yatendi.adapters.outbound.rerank.overlap import OverlapReranker
from yatendi.application.ports.embedder import Embedder
from yatendi.application.ports.reranker import Reranker
from yatendi.bootstrap.settings import Settings

CACHE = Path(".models")
DEFAULTS = Settings.model_fields


@pytest.fixture(
    params=[
        pytest.param("double", id="hashing"),
        pytest.param("real", id="local-model", marks=pytest.mark.models),
    ]
)
def embedder(request: pytest.FixtureRequest) -> Embedder:
    if request.param == "double":
        return HashingEmbedder()
    return LocalEmbedder(DEFAULTS["embedding_model"].default, CACHE)


@pytest.fixture(
    params=[
        pytest.param("double", id="word-overlap"),
        pytest.param("real", id="cross-encoder", marks=pytest.mark.models),
    ]
)
def reranker(request: pytest.FixtureRequest) -> Reranker:
    if request.param == "double":
        return OverlapReranker()
    return CrossEncoderReranker(DEFAULTS["reranker_model"].default, CACHE)


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


async def test_an_embedder_returns_one_unit_vector_of_384_dimensions_per_text(
    embedder: Embedder,
) -> None:
    texts = ["12 oz paper hot cup", "nitrile gloves, powder-free", "returns within 30 days"]
    vectors = await embedder.embed_documents(texts)
    assert len(vectors) == len(texts)
    for vector in vectors:
        assert len(vector) == 384  # the width of chunks.embedding
        assert math.isclose(math.sqrt(sum(x * x for x in vector)), 1.0, abs_tol=1e-3)
    assert await embedder.embed_documents([]) == []
    assert embedder.model


async def test_an_embedder_is_deterministic_and_puts_related_text_closer(
    embedder: Embedder,
) -> None:
    query = await embedder.embed_query("paper cup for hot coffee")
    assert query == pytest.approx(await embedder.embed_query("paper cup for hot coffee"), abs=1e-6)
    cup, gloves = await embedder.embed_documents(
        ["Double-wall paper cup for hot coffee and tea.", "Blue nitrile gloves for raw meat prep."]
    )
    assert cosine(query, cup) > cosine(query, gloves)


async def test_a_reranker_scores_every_passage_in_order_and_prefers_the_answer(
    reranker: Reranker,
) -> None:
    passages = [
        "Blue nitrile gloves for raw meat prep.",
        "Report damage within 5 business days of delivery, with photos of the carton.",
        "Corrugated pizza box, ships flat in bundles of 50.",
    ]
    scores = await reranker.score("how many days do I have to report damage", passages)
    assert len(scores) == len(passages)
    assert scores.index(max(scores)) == 1
    assert await reranker.score("anything", []) == []
    assert reranker.model
