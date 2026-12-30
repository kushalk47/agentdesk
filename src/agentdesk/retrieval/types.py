from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
