"""Bounded tool-calling loop shared by the specialist agents."""

from __future__ import annotations

from dataclasses import dataclass, field

from agentdesk.graph.state import ToolResult
from agentdesk.llm.base import LLM, Message
from agentdesk.tools.base import ToolRegistry


@dataclass
class AgentRun:
    text: str = ""
    tool_results: list[ToolResult] = field(default_factory=list)
    rounds: int = 0
    exceeded: bool = False


def run_agent(
    llm: LLM, system: str, user: str, registry: ToolRegistry, max_tool_rounds: int
) -> AgentRun:
    """Let the model call tools for at most `max_tool_rounds` rounds.

    After the last allowed round the model is called once more without tools to force a
    final answer; if it still asks for a tool the run is marked `exceeded` and the output
    guard will fall back.
    """
    messages = [Message("system", system), Message("user", user)]
    run = AgentRun()
    for attempt in range(max_tool_rounds + 1):
        last_chance = attempt == max_tool_rounds
        resp = llm.complete(messages, None if last_chance else registry.specs())
        if not resp.tool_calls:
            run.text = resp.content
            return run
        if last_chance:
            run.exceeded = True
            return run
        run.rounds += 1
        messages.append(Message("assistant", resp.content, tool_calls=resp.tool_calls))
        for call in resp.tool_calls:
            content = registry.execute(call)
            run.tool_results.append(
                ToolResult(id=f"T{len(run.tool_results) + 1}", tool=call.name, content=content)
            )
            messages.append(
                Message("tool", content, tool_call_id=call.id, name=call.name)
            )
    return run  # pragma: no cover - loop always returns above
