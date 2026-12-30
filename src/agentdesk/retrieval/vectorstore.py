"""Vector store interface and the in-memory numpy implementation."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from agentdesk.retrieval.embeddings import Vector
from agentdesk.retrieval.types import Chunk


class VectorStore(Protocol):
    def add(self, chunks: list[Chunk], embeddings: Vector) -> None: ...

    def search(self, query: Vector, top_k: int) -> list[tuple[Chunk, float]]: ...


class InMemoryVectorStore:
    """Exact cosine search (vectors are assumed L2-normalised, so dot product == cosine)."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._matrix: Vector | None = None

    def add(self, chunks: list[Chunk], embeddings: Vector) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        self._chunks.extend(chunks)
        self._matrix = (
            embeddings if self._matrix is None else np.vstack([self._matrix, embeddings])
        )

    def search(self, query: Vector, top_k: int) -> list[tuple[Chunk, float]]:
        if self._matrix is None or not self._chunks:
            return []
        scores = self._matrix @ query.reshape(-1)
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [(self._chunks[i], float(scores[i])) for i in order]
