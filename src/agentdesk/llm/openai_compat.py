"""OpenAI-compatible chat-completions client (OpenAI, vLLM, Ollama, LM Studio, ...)."""

from __future__ import annotations

import json
from typing import Any

import httpx

from agentdesk.llm.base import LLMError, LLMResponse, Message, ToolCall, ToolSpec


def to_openai_messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "assistant" and m.tool_calls:
            out.append(
                {
                    "role": "assistant",
                    "content": m.content or None,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                        }
                        for tc in m.tool_calls
                    ],
                }
            )
        elif m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
        else:
            out.append({"role": m.role, "content": m.content})
    return out


class OpenAICompatLLM:
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        client: httpx.Client | None = None,
    ) -> None:
        if client is None and not api_key:
            raise LLMError("OPENAI_API_KEY is not set")
        self._client = client or httpx.Client(timeout=30.0)
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._model = model

    def complete(self, messages: list[Message], tools: list[ToolSpec] | None = None) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": to_openai_messages(messages),
            "temperature": 0,
        }
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        try:
            resp = self._client.post(self._url, json=body, headers=self._headers)
            resp.raise_for_status()
            msg = resp.json()["choices"][0]["message"]
            calls = tuple(
                ToolCall(
                    tc["id"],
                    tc["function"]["name"],
                    json.loads(tc["function"]["arguments"] or "{}"),
                )
                for tc in msg.get("tool_calls") or []
            )
            return LLMResponse(content=msg.get("content") or "", tool_calls=calls)
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise LLMError(f"openai-compatible request failed: {type(exc).__name__}") from exc
