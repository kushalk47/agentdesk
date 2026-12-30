from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class ToolResult(TypedDict):
    id: str  # "T1", "T2", ... the citation handle
    tool: str
    content: str  # JSON string


class AgentState(TypedDict, total=False):
    user_message: str
    message: str  # redacted message that downstream nodes see
    blocked: bool
    block_reason: str
    pii: list[str]
    route: str
    tool_results: list[ToolResult]
    rounds: int
    exceeded: bool
    clarification: bool
    draft: str
    answer: str
    grounded: bool
    fell_back: bool
    sources: list[dict[str, Any]]
    trace: Annotated[list[str], operator.add]
