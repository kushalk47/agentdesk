"""pgvector-backed store. Needs `pip install agentdesk[pgvector]` and a Postgres with the
`vector` extension (see docker-compose.yml). Vectors are sent as text literals, so the
`pgvector` Python package is not required."""

from __future__ import annotations

from typing import Any

from agentdesk.retrieval.embeddings import Vector
from agentdesk.retrieval.types import Chunk


def _literal(vec: Vector) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec.tolist()) + "]"


class PgVectorStore:
    def __init__(self, dsn: str, dim: int, table: str = "policy_chunks") -> None:
        import psycopg

        if not table.isidentifier():
            raise ValueError("invalid table name")
        self._table = table
        self._conn: Any = psycopg.connect(dsn, autocommit=True)
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        self._conn.execute(
            f"CREATE TABLE IF NOT EXISTS {table} ("  # noqa: S608 - identifier validated above
            f"id TEXT PRIMARY KEY, source TEXT NOT NULL, text TEXT NOT NULL, "
            f"embedding vector({int(dim)}) NOT NULL)"
        )

    def add(self, chunks: list[Chunk], embeddings: Vector) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        with self._conn.cursor() as cur:
            for chunk, vec in zip(chunks, embeddings, strict=True):
                cur.execute(
                    f"INSERT INTO {self._table} (id, source, text, embedding) "
                    "VALUES (%s, %s, %s, %s::vector) "
                    "ON CONFLICT (id) DO UPDATE SET text = EXCLUDED.text, "
                    "source = EXCLUDED.source, embedding = EXCLUDED.embedding",
                    (chunk.id, chunk.source, chunk.text, _literal(vec)),
                )

    def search(self, query: Vector, top_k: int) -> list[tuple[Chunk, float]]:
        rows = self._conn.execute(
            f"SELECT id, source, text, 1 - (embedding <=> %s::vector) AS score "
            f"FROM {self._table} ORDER BY embedding <=> %s::vector LIMIT %s",
            (_literal(query.reshape(-1)), _literal(query.reshape(-1)), top_k),
        ).fetchall()
        return [(Chunk(id=r[0], source=r[1], text=r[2]), float(r[3])) for r in rows]
