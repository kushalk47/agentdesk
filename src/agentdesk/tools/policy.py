"""Policy search tool backed by the hybrid retriever."""

from __future__ import annotations

from pydantic import BaseModel, Field

from agentdesk.retrieval.hybrid import HybridRetriever
from agentdesk.tools.base import Tool


class SearchArgs(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=8)


class SearchHit(BaseModel):
    source: str
    text: str
    score: float


class SearchResult(BaseModel):
    results: list[SearchHit]


def policy_tools(retriever: HybridRetriever) -> list[Tool]:
    def search_policies(args: SearchArgs) -> SearchResult:
        hits = retriever.search(args.query, top_k=args.top_k)
        return SearchResult(
            results=[
                SearchHit(source=h.chunk.source, text=h.chunk.text, score=round(h.score, 5))
                for h in hits
            ]
        )

    return [
        Tool("search_policies", "Search company policy documents.", SearchArgs, search_policies)
    ]
