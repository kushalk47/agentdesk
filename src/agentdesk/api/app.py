"""FastAPI app: POST /chat (SSE) and GET /health."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agentdesk.service import AgentDesk


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def create_app(desk: AgentDesk | None = None) -> FastAPI:
    app = FastAPI(title="agentdesk")
    state: dict[str, AgentDesk] = {}
    if desk is not None:
        state["desk"] = desk

    def get_desk() -> AgentDesk:
        if "desk" not in state:
            state["desk"] = AgentDesk.from_settings()
        return state["desk"]

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/chat")
    def chat(req: ChatRequest) -> StreamingResponse:
        def events() -> Iterator[str]:
            try:
                final: dict[str, Any] = {}
                for node, delta in get_desk().stream(req.message):
                    yield _sse("step", {"node": node, "trace": delta.get("trace", [])})
                    if "route" in delta:
                        yield _sse("route", {"route": delta["route"]})
                    if "answer" in delta:
                        final.update(delta)
                answer = str(final.get("answer", ""))
                for word in answer.split(" "):
                    yield _sse("token", {"text": word + " "})
                yield _sse(
                    "done",
                    {
                        "answer": answer,
                        "grounded": final.get("grounded", False),
                        "refused": bool(final.get("blocked") or final.get("fell_back")),
                        "sources": final.get("sources", []),
                    },
                )
            except Exception:
                yield _sse("error", {"message": "internal error"})

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


def app_factory() -> FastAPI:
    """Entry point for `uvicorn agentdesk.api.app:app_factory --factory`."""
    return create_app()
