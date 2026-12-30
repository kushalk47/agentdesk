"""Embedders. The hashing embedder is deterministic and needs no network or model download."""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from agentdesk.retrieval.text import tokenize

Vector = NDArray[np.float32]


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> Vector: ...


class HashingEmbedder:
    """Signed feature hashing over unigrams and bigrams, L2-normalised.

    A stand-in for a neural embedding model: swap in any `Embedder` (e.g. an API-backed one)
    without touching the stores or the retriever.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> Vector:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = tokenize(text)
            feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]
            for f in feats:
                digest = hashlib.blake2b(f.encode(), digest_size=8).digest()
                h = int.from_bytes(digest, "big")
                out[row, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
            norm = np.linalg.norm(out[row])
            if norm > 0:
                out[row] /= norm
        return out
