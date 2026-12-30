"""Ingestion: LlamaIndex SimpleDirectoryReader + SentenceSplitter over markdown files."""

from __future__ import annotations

from pathlib import Path

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter

from agentdesk.retrieval.types import Chunk


def _sections(markdown: str) -> list[tuple[str, str]]:
    """Split markdown into (heading path, body) pairs on '#'/'##' lines."""
    title, heading = "", ""
    sections: list[tuple[str, list[str]]] = []
    for line in markdown.splitlines():
        if line.startswith("## "):
            heading = line[3:].strip()
            sections.append((f"{title} - {heading}" if title else heading, []))
        elif line.startswith("# "):
            title = line[2:].strip()
        elif sections:
            sections[-1][1].append(line)
    return [(h, "\n".join(body).strip()) for h, body in sections if "".join(body).strip()]


def load_chunks(docs_dir: str | Path, chunk_size: int = 128, overlap: int = 16) -> list[Chunk]:
    """Read every .md file under docs_dir, split by section, then into sentence-aligned chunks.

    Each chunk is prefixed with its "Document title - Section" line so a chunk stays
    meaningful (and retrievable) on its own.
    """
    path = Path(docs_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"docs directory not found: {path}")
    documents = SimpleDirectoryReader(
        input_dir=str(path), required_exts=[".md"], recursive=True
    ).load_data()
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks: list[Chunk] = []
    per_source: dict[str, int] = {}
    for doc in sorted(documents, key=lambda d: str(d.metadata.get("file_name", ""))):
        source = str(doc.metadata.get("file_name", "unknown"))
        for heading, body in _sections(doc.get_content()):
            for piece in splitter.split_text(body):
                n = per_source.get(source, 0)
                per_source[source] = n + 1
                chunks.append(
                    Chunk(id=f"{source}#{n}", text=f"{heading}\n{piece.strip()}", source=source)
                )
    return chunks
