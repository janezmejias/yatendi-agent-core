"""Search: which product, and what the business's documents say.

`search_catalog` shows the split this whole design rests on. The index answers
"which products match?". Then the catalog repository is asked, in one query,
what those products cost and how many are in stock right now. The numbers in
the result never come from the index.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field

from yatendi.application.ports.catalog_repo import CatalogRepository
from yatendi.application.ports.knowledge_store import KnowledgeStore
from yatendi.application.retrieval.pipeline import Retriever
from yatendi.application.tools.registry import Tool, ToolFailure, ToolInput
from yatendi.domain.identity import Principal, Scope
from yatendi.domain.retrieval import DocKind, Filters, SearchQuery

KNOWLEDGE_TOOL = "search_policies"


class SearchCatalogInput(ToolInput):
    query: str = Field(
        min_length=2,
        max_length=300,
        description=(
            "What the customer is looking for, in their words ('something to carry four "
            "coffees'), or an item number such as #4127."
        ),
    )
    category: str | None = Field(
        default=None, max_length=40, description="Limit the search to one catalog category."
    )
    max_unit_price: Decimal | None = Field(
        default=None,
        gt=0,
        le=1000,
        description=(
            "Highest acceptable price per single unit, in dollars, at the minimum order "
            "quantity. Twenty cents is 0.20."
        ),
    )
    in_stock_only: bool = Field(
        default=False, description="Only products that can ship now in the minimum order quantity."
    )
    limit: int = Field(default=5, ge=1, le=10)


class CatalogMatch(BaseModel):
    ref: str = Field(description="Cite this when you mention the product, e.g. [item:4127].")
    item_number: str
    name: str
    description: str
    category: str
    unit_price: Decimal
    case_price: Decimal
    units_per_case: int
    min_order_cases: int
    lead_time_days: int
    cases_in_stock: int
    variants_in_stock: list[str]


class CatalogResults(BaseModel):
    results: list[CatalogMatch]
    notes: list[str] = Field(default_factory=list)


class SearchPoliciesInput(ToolInput):
    query: str = Field(
        min_length=2,
        max_length=300,
        description="The question about returns, shipping, payment, ordering rules or materials.",
    )
    limit: int = Field(default=4, ge=1, le=8)


class Passage(BaseModel):
    ref: str = Field(description="Cite this when you use the passage, e.g. [doc:returns#2].")
    title: str
    text: str


class PolicyResults(BaseModel):
    passages: list[Passage]


def search_tools(
    retriever: Retriever, catalog: CatalogRepository, knowledge: KnowledgeStore
) -> list[Tool[Any]]:
    async def search_catalog(principal: Principal, args: SearchCatalogInput) -> CatalogResults:
        if args.category is not None:
            categories = await catalog.categories(principal)
            if args.category not in categories:
                raise ToolFailure("unknown_category", f"Categories are: {', '.join(categories)}.")

        filters = Filters(args.category, args.max_unit_price, args.in_stock_only)
        found = await retriever.search(
            principal, SearchQuery(args.query, DocKind.PRODUCT, filters, args.limit)
        )
        # Price and stock come from the transactional tables, now, in one query.
        ids = [c.product_id for c in found.passages if c.product_id is not None]
        products = await catalog.by_ids(principal, ids)

        matches: list[CatalogMatch] = []
        for candidate in found.passages:
            product = products.get(candidate.product_id) if candidate.product_id else None
            if product is None:
                continue  # removed from the catalog since it was indexed: the truth wins
            minimum = product.min_order_cases
            matches.append(
                CatalogMatch(
                    ref=candidate.ref,
                    item_number=product.item_number,
                    name=product.name,
                    description=product.description,
                    category=product.category,
                    unit_price=product.unit_price(minimum),
                    case_price=product.case_price(minimum),
                    units_per_case=product.case_pack.units_per_case,
                    min_order_cases=minimum,
                    lead_time_days=product.lead_time_days,
                    cases_in_stock=product.stock_cases,
                    variants_in_stock=[
                        f"{v.sku} ({v.color or v.size})" for v in product.variants if v.stock_cases
                    ],
                )
            )
        return CatalogResults(results=matches, notes=list(found.degraded))

    async def search_policies(principal: Principal, args: SearchPoliciesInput) -> PolicyResults:
        passages = await knowledge.lookup(principal, args.query, args.limit)
        return PolicyResults(
            passages=[Passage(ref=p.ref, title=p.title, text=p.content) for p in passages]
        )

    return [
        Tool(
            name="search_catalog",
            description=(
                "Find products in the catalog by description or item number, optionally "
                "limited by category, price per unit and availability. Returns current prices "
                "and stock. Use the filters for anything numeric instead of putting numbers "
                "in the query text."
            ),
            input_model=SearchCatalogInput,
            output_model=CatalogResults,
            scopes=frozenset({Scope.CATALOG_READ}),
            mutates=False,
            handler=search_catalog,
        ),
        Tool(
            name=KNOWLEDGE_TOOL,
            description=(
                "Look up the business's own documents: returns and damaged goods, shipping "
                "and delivery, payment terms, ordering rules and the materials guide. Use it "
                "before answering any question about how the business works."
            ),
            input_model=SearchPoliciesInput,
            output_model=PolicyResults,
            scopes=frozenset({Scope.KNOWLEDGE_READ}),
            mutates=False,
            handler=search_policies,
        ),
    ]
