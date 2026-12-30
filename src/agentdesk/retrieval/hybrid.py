"""Hybrid retriever: BM25 + vector similarity fused with RRF (k=60)."""

from __future__ import annotations

from rank_bm25 import BM25Okapi

from agentdesk.retrieval.embeddings import Embedder
from agentdesk.retrieval.rrf import rrf_fuse
from agentdesk.retrieval.text import tokenize
from agentdesk.retrieval.types import Chunk, Hit
from agentdesk.retrieval.vectorstore import VectorStore

RRF_K = 60


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        store: VectorStore,
        *,
        index_vectors: bool = True,
        candidates: int = 10,
    ) -> None:
        self._chunks = {c.id: c for c in chunks}
        self._order = [c.id for c in chunks]
        self._embedder = embedder
        self._store = store
        self._candidates = candidates
        self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks]) if chunks else None
        if index_vectors and chunks:
            store.add(chunks, embedder.embed([c.text for c in chunks]))

    def bm25_ranking(self, query: str) -> list[str]:
        if self._bm25 is None:
            return []
        q = tokenize(query)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return [self._order[i] for i in ranked[: self._candidates] if scores[i] > 0]

    def vector_ranking(self, query: str) -> list[str]:
        vec = self._embedder.embed([query])
        return [c.id for c, _ in self._store.search(vec, self._candidates)]

    def search(self, query: str, top_k: int = 3) -> list[Hit]:
        fused = rrf_fuse([self.bm25_ranking(query), self.vector_ranking(query)], k=RRF_K)
        return [Hit(self._chunks[cid], score) for cid, score in fused[:top_k]]
