"""Typed tools: pydantic argument models, JSON-schema export, safe execution."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from agentdesk.llm.base import ToolCall, ToolSpec


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[Any], BaseModel | dict[str, Any]]

    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, self.args_model.model_json_schema())


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {t.name: t for t in tools}

    def specs(self) -> list[ToolSpec]:
        return [t.spec() for t in self._tools.values()]

    def execute(self, call: ToolCall) -> str:
        """Run a tool call and return a JSON string. Never raises: errors become results."""
        tool = self._tools.get(call.name)
        if tool is None:
            return json.dumps({"error": f"unknown tool {call.name!r}"})
        try:
            args = tool.args_model.model_validate(call.arguments)
        except ValidationError as exc:
            msgs = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            return json.dumps({"error": f"invalid arguments: {msgs}"})
        try:
            result = tool.fn(args)
        except Exception as exc:  # tool bugs must not crash the graph
            return json.dumps({"error": f"tool failed: {type(exc).__name__}"})
        payload = result.model_dump() if isinstance(result, BaseModel) else result
        return json.dumps(payload)
