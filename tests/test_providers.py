from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from agentdesk.config import Settings
from agentdesk.llm.base import LLMError, Message, ToolCall, ToolSpec
from agentdesk.llm.factory import make_llm
from agentdesk.llm.fake import FakeLLM
from agentdesk.llm.gemini import GeminiLLM, to_gemini_contents
from agentdesk.llm.openai_compat import OpenAICompatLLM, to_openai_messages

HISTORY = [
    Message("system", "be nice"),
    Message("user", "status?"),
    Message("assistant", "", tool_calls=(ToolCall("c1", "a", {"x": 1}), ToolCall("c2", "b", {}))),
    Message("tool", '{"ok": 1}', tool_call_id="c1", name="a"),
    Message("tool", '{"ok": 2}', tool_call_id="c2", name="b"),
]


def test_gemini_conversion_groups_tool_results() -> None:
    system, contents = to_gemini_contents(HISTORY)
    assert system == "be nice"
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[1].parts is not None and len(contents[1].parts) == 2
    assert contents[2].parts is not None and len(contents[2].parts) == 2


def test_gemini_complete_parses_function_calls() -> None:
    from google.genai import types

    captured: dict[str, Any] = {}

    class Models:
        def generate_content(self, **kw: Any) -> Any:
            captured.update(kw)
            part = types.Part(
                function_call=types.FunctionCall(
                    name="get_order_status", args={"order_id": "ORD-1001"}
                )
            )
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))]
            )

    llm = GeminiLLM("k", client=SimpleNamespace(models=Models()))
    spec = ToolSpec("get_order_status", "d", {"type": "object", "properties": {}})
    out = llm.complete([Message("system", "s"), Message("user", "u")], [spec])
    assert out.tool_calls[0].name == "get_order_status"
    assert out.tool_calls[0].arguments == {"order_id": "ORD-1001"}
    assert captured["config"].tools is not None


def test_gemini_requires_key() -> None:
    with pytest.raises(LLMError):
        GeminiLLM("")


def test_openai_messages_shape() -> None:
    msgs = to_openai_messages(HISTORY)
    assert msgs[2]["tool_calls"][0]["function"]["arguments"] == '{"x": 1}'
    assert msgs[3] == {"role": "tool", "tool_call_id": "c1", "content": '{"ok": 1}'}


def test_openai_compat_roundtrip_with_mock_transport() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "t1",
                                    "type": "function",
                                    "function": {"name": "x", "arguments": '{"a": 2}'},
                                }
                            ],
                        }
                    }
                ]
            },
        )

    llm = OpenAICompatLLM(
        "sk",
        base_url="http://local/v1/",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    out = llm.complete([Message("user", "hi")], [ToolSpec("x", "d", {"type": "object"})])
    assert seen["url"] == "http://local/v1/chat/completions" and seen["auth"] == "Bearer sk"
    assert seen["body"]["tools"][0]["function"]["name"] == "x"
    assert out.tool_calls == (ToolCall("t1", "x", {"a": 2}),)


def test_openai_http_error_becomes_llm_error() -> None:
    llm = OpenAICompatLLM(
        "sk", client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    )
    with pytest.raises(LLMError):
        llm.complete([Message("user", "hi")])


def test_factory() -> None:
    assert isinstance(make_llm(Settings()), FakeLLM)
    with pytest.raises(ValueError):
        make_llm(Settings(llm_provider="nope"))
    with pytest.raises(LLMError):
        make_llm(Settings(llm_provider="gemini"))
