"""Retrieval logic that needs no database: references, documents, chunking, the pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import uuid4

import pytest

from tests.unit.test_domain import cup
from yatendi.adapters.outbound.embeddings.hashing import HashingEmbedder
from yatendi.adapters.outbound.fetch.extract import FileTextExtractor, html_to_text
from yatendi.adapters.outbound.rerank.overlap import OverlapReranker
from yatendi.application.ports.search_index import CandidateRequest
from yatendi.application.retrieval.pipeline import RetrievalConfig, Retriever
from yatendi.application.tracing import start_trace
from yatendi.domain.identity import ActorKind, Principal
from yatendi.domain.knowledge import chunk_document, product_document
from yatendi.domain.retrieval import Candidate, DocKind, Lane, SearchQuery, item_references

WHO = Principal(uuid4(), uuid4(), None, frozenset(), ActorKind.SESSION, "test")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("#4127", ("4127",)),
        ("do you have item 4127 in black?", ("4127",)),
        ("price for sku 4127-BK and #5521", ("4127", "5521")),
        ("4127", ("4127",)),
        ("I need 2000 cups by Friday", ()),  # a quantity, not an item
        ("something for hot drinks under 20 cents", ()),
        ("#4127 and again #4127", ("4127",)),
    ],
)
def test_item_numbers_are_recognized_only_when_the_text_says_so(
    text: str, expected: tuple[str, ...]
) -> None:
    assert item_references(text) == expected


def test_a_product_document_has_no_price_and_no_stock() -> None:
    product = cup(
        description="Double-wall cup for hot drinks.",
        attributes={"family": "hot-cup", "size_oz": 12, "compostable": True, "wrapped": False},
        ordering_rules="Minimum order 2 cases.",
    )
    document = product_document(product)
    assert document.title == "#4127 12 oz Double-Wall Paper Hot Cup"
    assert "compostable" in document.content and "size oz 12" in document.content
    assert "wrapped" not in document.content  # a False attribute says nothing
    assert "white, black" in document.content
    for volatile in ("60.00", "58.20", "40", "in stock"):
        assert volatile not in document.content
    # Changing the price or the stock does not change the document, so it is not re-embedded.
    repriced = cup(description=product.description, attributes=product.attributes,
                   ordering_rules=product.ordering_rules, price_breaks=())  # fmt: skip
    assert product_document(repriced).content_hash == document.content_hash


def test_documents_are_chunked_by_heading_and_keep_their_title() -> None:
    text = "# Returns\n\nIntro.\n\n## Damaged goods\n\nReport in 5 days.\n\nKeep the box.\n\n## Credits\n\nWithin 7 days."
    chunks = chunk_document("Returns", text)
    assert [c.title for c in chunks] == ["Returns", "Returns > Damaged goods", "Returns > Credits"]
    assert chunks[1].content == "Report in 5 days. Keep the box."
    assert [c.ordinal for c in chunks] == [0, 1, 2]


def test_a_long_section_is_split_between_paragraphs() -> None:
    text = "\n\n".join(f"Paragraph {n} " + "word " * 40 for n in range(6))
    chunks = chunk_document("Guide", text, max_chars=500)
    assert len(chunks) > 1
    assert all(len(c.content) <= 500 for c in chunks)
    assert all(c.content.startswith("Paragraph") for c in chunks)


def test_html_becomes_text_with_headings_and_without_scripts() -> None:
    html = "<html><head><style>p{}</style><script>alert(1)</script></head><body><nav>Menu</nav><h2>Hours</h2><p>Open <b>daily</b>.</p></body></html>"
    assert html_to_text(html) == "## Hours\n\nOpen daily."
    extractor = FileTextExtractor()
    assert extractor.extract(b"# Hi", media_type=None, filename="notes.md") == "# Hi"
    with pytest.raises(ValueError, match="unsupported"):
        extractor.extract(b"\x00", media_type="application/zip", filename="a.zip")


async def test_the_hashing_embedder_is_deterministic_and_normalized() -> None:
    embedder = HashingEmbedder()
    one, two = await embedder.embed_documents(["paper hot cups", "paper hot cup"])
    assert one == await embedder.embed_query("paper hot cups")
    assert abs(sum(x * x for x in one) - 1.0) < 1e-9
    other = await embedder.embed_query("nitrile gloves")
    cosine = lambda a, b: sum(x * y for x, y in zip(a, b, strict=True))  # noqa: E731
    assert cosine(one, two) > 0.9 > cosine(one, other)


# --- the pipeline, with every port faked ------------------------------------------


def candidate(n: int, content: str, *lanes: Lane) -> Candidate:
    return Candidate(n, f"item:{n}", f"Item {n}", content, uuid4(), 1.0 / n, frozenset(lanes))


class FakeIndex:
    def __init__(self, found: list[Candidate]) -> None:
        self.found = found
        self.requests: list[CandidateRequest] = []

    async def candidates(self, _: Principal, request: CandidateRequest) -> list[Candidate]:
        self.requests.append(request)
        return self.found


class Broken:
    model = "broken"

    async def embed_query(self, _: str) -> list[float]:
        raise ConnectionError("model server is down")

    async def embed_documents(self, _: Sequence[str]) -> list[list[float]]:
        raise ConnectionError("model server is down")

    async def score(self, _: str, __: Sequence[str]) -> list[float]:
        raise ConnectionError("model server is down")


FOUND = [
    candidate(1, "kraft paper bag", Lane.VECTOR),
    candidate(2, "paper hot cup with lid", Lane.LEXICAL, Lane.VECTOR),
    candidate(3, "insulated paper hot cup", Lane.LEXICAL),
]
QUERY = SearchQuery("insulated hot cup", DocKind.PRODUCT, limit=3)


async def test_the_reranker_reorders_the_candidates() -> None:
    index = FakeIndex(FOUND)
    found = await Retriever(index, HashingEmbedder(), OverlapReranker()).search(WHO, QUERY)
    assert [p.chunk_id for p in found.passages] == [3, 2, 1]
    assert found.degraded == ()
    assert index.requests[0].embedding is not None


async def test_without_a_reranker_the_fused_order_stands() -> None:
    found = await Retriever(FakeIndex(FOUND), HashingEmbedder()).search(WHO, QUERY)
    assert [p.chunk_id for p in found.passages] == [1, 2, 3]


async def test_an_item_found_by_its_number_stays_first() -> None:
    by_number = candidate(9, "unrelated text", Lane.EXACT)
    index = FakeIndex([by_number, *FOUND])
    query = SearchQuery("#0009 insulated hot cup", DocKind.PRODUCT, limit=4)
    found = await Retriever(index, HashingEmbedder(), OverlapReranker()).search(WHO, query)
    assert [p.chunk_id for p in found.passages] == [9, 3, 2, 1]
    assert index.requests[0].references == ("0009",)


async def test_a_failing_embedder_drops_the_vector_lane_and_says_so() -> None:
    index = FakeIndex(FOUND)
    with start_trace() as trace:
        found = await Retriever(index, Broken(), OverlapReranker()).search(WHO, QUERY)
    assert found.passages
    assert Lane.VECTOR not in index.requests[0].lanes
    assert "vector search unavailable" in found.degraded[0]
    assert any(s.name == "retrieve.embed" and s.attributes.get("degraded") for s in trace.spans)


async def test_a_failing_reranker_falls_back_to_the_fused_order_and_says_so() -> None:
    found = await Retriever(FakeIndex(FOUND), HashingEmbedder(), Broken()).search(WHO, QUERY)
    assert [p.chunk_id for p in found.passages] == [1, 2, 3]
    assert "reranker unavailable" in found.degraded[0]


async def test_context_is_deduplicated_and_kept_within_budget() -> None:
    long = "word " * 400  # about 500 tokens
    found = [candidate(1, long), candidate(2, long), candidate(3, long + "b"), candidate(4, "x")]
    tight = RetrievalConfig(rerank=False, token_budget=600)
    result = await Retriever(FakeIndex(found), HashingEmbedder(), config=tight).search(
        WHO, SearchQuery("anything", DocKind.KNOWLEDGE, limit=10)
    )
    assert [p.chunk_id for p in result.passages] == [1]  # 2 repeats 1; 3 would bust the budget
