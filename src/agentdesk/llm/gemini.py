"""Gemini provider via the google-genai SDK."""

from __future__ import annotations

import json
from typing import Any

from google import genai
from google.genai import types

from agentdesk.llm.base import LLMError, LLMResponse, Message, ToolCall, ToolSpec


def to_gemini_contents(messages: list[Message]) -> tuple[str | None, list[types.Content]]:
    """Split out the system prompt and convert the rest to Gemini `Content` objects.

    Consecutive tool results are merged into one user turn, as the API expects.
    """
    system: str | None = None
    contents: list[types.Content] = []
    for m in messages:
        if m.role == "system":
            system = m.content
        elif m.role == "user":
            contents.append(types.Content(role="user", parts=[types.Part(text=m.content)]))
        elif m.role == "assistant":
            parts: list[types.Part] = []
            if m.content:
                parts.append(types.Part(text=m.content))
            for tc in m.tool_calls:
                parts.append(
                    types.Part(function_call=types.FunctionCall(name=tc.name, args=tc.arguments))
                )
            contents.append(types.Content(role="model", parts=parts))
        else:  # tool
            part = types.Part.from_function_response(
                name=m.name or "tool", response={"result": json.loads(m.content)}
            )
            if contents and contents[-1].role == "user" and _is_tool_turn(contents[-1]):
                assert contents[-1].parts is not None
                contents[-1].parts.append(part)
            else:
                contents.append(types.Content(role="user", parts=[part]))
    return system, contents


def _is_tool_turn(content: types.Content) -> bool:
    return bool(content.parts) and all(p.function_response is not None for p in content.parts or [])


class GeminiLLM:
    def __init__(self, api_key: str, model: str = "gemini-2.0-flash",
                 client: Any | None = None) -> None:
        if client is None and not api_key:
            raise LLMError("GEMINI_API_KEY is not set")
        self._client = client or genai.Client(api_key=api_key)
        self._model = model

    def complete(
        self, messages: list[Message], tools: list[ToolSpec] | None = None
    ) -> LLMResponse:
        system, contents = to_gemini_contents(messages)
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.0,
            tools=[
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t.name,
                            description=t.description,
                            parameters_json_schema=t.parameters,
                        )
                        for t in tools
                    ]
                )
            ]
            if tools
            else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        try:
            resp = self._client.models.generate_content(
                model=self._model, contents=contents, config=config
            )
        except Exception as exc:
            raise LLMError(f"gemini request failed: {type(exc).__name__}") from exc
        calls: list[ToolCall] = []
        texts: list[str] = []
        candidates = resp.candidates or []
        parts = (candidates[0].content.parts or []) if candidates and candidates[0].content else []
        for i, part in enumerate(parts, start=1):
            if part.function_call is not None and part.function_call.name:
                fc = part.function_call
                calls.append(ToolCall(fc.id or f"call_{i}", fc.name or "", dict(fc.args or {})))
            elif part.text:
                texts.append(part.text)
        return LLMResponse(content="".join(texts), tool_calls=tuple(calls))
