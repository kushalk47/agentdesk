"""Needs Postgres with pgvector; runs in CI (docker service), skipped locally."""

from __future__ import annotations

import os

import pytest

from agentdesk.retrieval.embeddings import HashingEmbedder
from agentdesk.retrieval.types import Chunk

pytestmark = pytest.mark.docker

DSN = os.environ.get("PGVECTOR_TEST_DSN")


@pytest.mark.skipif(not DSN, reason="PGVECTOR_TEST_DSN not set")
def test_pgvector_roundtrip() -> None:
    from agentdesk.retrieval.pgvector import PgVectorStore

    assert DSN is not None
    e = HashingEmbedder()
    store = PgVectorStore(DSN, e.dim, table="test_chunks")
    chunks = [Chunk("a", "express shipping cost", "s.md"), Chunk("b", "warranty coverage", "w.md")]
    store.add(chunks, e.embed([c.text for c in chunks]))
    top = store.search(e.embed(["express shipping"]), 1)
    assert top[0][0].id == "a"
