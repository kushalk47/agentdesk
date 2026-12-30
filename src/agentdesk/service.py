"""Wiring: settings -> retriever, tools, LLM, compiled graph."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from agentdesk.config import Settings
from agentdesk.graph.builder import Deps, build_graph
from agentdesk.graph.state import AgentState
from agentdesk.llm.base import LLM
from agentdesk.llm.factory import make_llm
from agentdesk.retrieval.embeddings import HashingEmbedder
from agentdesk.retrieval.hybrid import HybridRetriever
from agentdesk.retrieval.ingest import load_chunks
from agentdesk.retrieval.vectorstore import InMemoryVectorStore, VectorStore
from agentdesk.tools.base import ToolRegistry
from agentdesk.tools.handoff import handoff_tools
from agentdesk.tools.orders import order_tools
from agentdesk.tools.policy import policy_tools


@dataclass
class ChatResult:
    answer: str
    route: str | None
    blocked: bool
    block_reason: str | None
    grounded: bool
    fell_back: bool
    sources: list[dict[str, Any]]
    trace: list[str] = field(default_factory=list)

    @property
    def refused(self) -> bool:
        """True when the assistant declined: blocked by the input guard or fell back."""
        return self.blocked or self.fell_back


def _result(state: AgentState) -> ChatResult:
    return ChatResult(
        answer=state.get("answer", ""),
        route=state.get("route"),
        blocked=state.get("blocked", False),
        block_reason=state.get("block_reason"),
        grounded=state.get("grounded", False),
        fell_back=state.get("fell_back", False),
        sources=state.get("sources", []),
        trace=state.get("trace", []),
    )


class AgentDesk:
    def __init__(self, llm: LLM, retriever: HybridRetriever, max_tool_rounds: int = 3) -> None:
        self.retriever = retriever
        self._graph = build_graph(
            Deps(
                llm=llm,
                order_tools=ToolRegistry(order_tools()),
                policy_tools=ToolRegistry(policy_tools(retriever)),
                handoff_tools=ToolRegistry(handoff_tools()),
                max_tool_rounds=max_tool_rounds,
            )
        )

    @classmethod
    def from_settings(cls, settings: Settings | None = None, llm: LLM | None = None) -> AgentDesk:
        s = settings or Settings.from_env()
        chunks = load_chunks(s.docs_dir)
        embedder = HashingEmbedder()
        store: VectorStore
        if s.vector_store == "pgvector":
            from agentdesk.retrieval.pgvector import PgVectorStore

            store = PgVectorStore(s.database_url, embedder.dim)
        else:
            store = InMemoryVectorStore()
        retriever = HybridRetriever(chunks, embedder, store)
        return cls(llm or make_llm(s), retriever, s.max_tool_rounds)

    def chat(self, message: str) -> ChatResult:
        return _result(self._graph.invoke({"user_message": message, "trace": []}))

    def stream(self, message: str) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield (node_name, state_update) as each graph node finishes."""
        for update in self._graph.stream(
            {"user_message": message, "trace": []}, stream_mode="updates"
        ):
            for node, delta in update.items():
                yield node, delta
