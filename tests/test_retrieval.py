from __future__ import annotations

import numpy as np

from agentdesk.retrieval.embeddings import HashingEmbedder
from agentdesk.retrieval.hybrid import HybridRetriever
from agentdesk.retrieval.ingest import load_chunks
from agentdesk.retrieval.types import Chunk
from agentdesk.retrieval.vectorstore import InMemoryVectorStore


def make() -> HybridRetriever:
    return HybridRetriever(
        load_chunks("docs/sample_policies"), HashingEmbedder(), InMemoryVectorStore()
    )


def test_ingestion_keeps_section_heading_and_source() -> None:
    chunks = load_chunks("docs/sample_policies")
    assert {c.source for c in chunks} == {
        "returns.md",
        "shipping.md",
        "warranty.md",
        "payments.md",
        "account.md",
    }
    assert all("\n" in c.text for c in chunks)
    assert any(c.text.startswith("Returns and Refunds Policy - Return window") for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_embedder_is_normalised_and_deterministic() -> None:
    e = HashingEmbedder()
    a, b = e.embed(["return window"]), e.embed(["return window"])
    assert np.allclose(a, b) and abs(float(np.linalg.norm(a[0])) - 1.0) < 1e-5


def test_in_memory_store_ranks_by_cosine() -> None:
    e = HashingEmbedder()
    chunks = [Chunk("1", "express shipping cost", "s"), Chunk("2", "warranty coverage", "w")]
    store = InMemoryVectorStore()
    store.add(chunks, e.embed([c.text for c in chunks]))
    top = store.search(e.embed(["how much is express shipping"]), 2)
    assert top[0][0].id == "1" and top[0][1] > top[1][1]


def test_empty_store_returns_nothing() -> None:
    assert InMemoryVectorStore().search(HashingEmbedder().embed(["x"]), 3) == []


def test_hybrid_finds_the_right_document() -> None:
    r = make()
    assert r.search("how much does express shipping cost", 1)[0].chunk.source == "shipping.md"
    assert r.search("what does the warranty cover", 1)[0].chunk.source == "warranty.md"


def test_hybrid_fuses_both_rankings() -> None:
    r = make()
    q = "refund timing for returned items"
    fused = [h.chunk.id for h in r.search(q, 3)]
    union = set(r.bm25_ranking(q)) | set(r.vector_ranking(q))
    assert set(fused) <= union
    assert fused[0] in r.bm25_ranking(q)[:3] or fused[0] in r.vector_ranking(q)[:3]


def test_bm25_returns_nothing_for_unseen_terms() -> None:
    assert make().bm25_ranking("zzzxqv") == []
