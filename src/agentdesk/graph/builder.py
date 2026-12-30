"""LangGraph assembly: input guard -> router -> specialist -> output guard."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from langgraph.graph import END, START, StateGraph

from agentdesk.graph.agent_loop import AgentRun, run_agent
from agentdesk.graph.state import AgentState
from agentdesk.guards.input import REFUSALS, check_input
from agentdesk.guards.output import FALLBACK, check_output
from agentdesk.llm import prompts
from agentdesk.llm.base import LLM, Message
from agentdesk.tools.base import ToolRegistry


@dataclass
class Deps:
    llm: LLM
    order_tools: ToolRegistry
    policy_tools: ToolRegistry
    handoff_tools: ToolRegistry
    max_tool_rounds: int = 3


def parse_route(raw: str) -> str:
    """First word of the router reply; anything unrecognised escalates to a human."""
    words = raw.strip().lower().split()
    word = words[0].strip(".,:;\"'`") if words else ""
    return word if word in prompts.ROUTES else "escalation"


def _sources(state: AgentState, cited: list[int]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    results = {r["id"]: r for r in state.get("tool_results", [])}
    for n in cited:
        res = results.get(f"T{n}")
        if res is None:
            continue
        entry: dict[str, Any] = {"id": res["id"], "tool": res["tool"]}
        if res["tool"] == "search_policies":
            try:
                hits = json.loads(res["content"]).get("results", [])
                entry["documents"] = sorted({h["source"] for h in hits})
            except (ValueError, KeyError, TypeError):
                entry["documents"] = []
        out.append(entry)
    return out


def build_graph(deps: Deps) -> Any:
    def input_guard(state: AgentState) -> AgentState:
        res = check_input(state.get("user_message", ""))
        if not res.allowed:
            reason = res.reason or "guard_error"
            return {
                "blocked": True,
                "block_reason": reason,
                "answer": REFUSALS[reason],
                "grounded": False,
                "fell_back": False,
                "sources": [],
                "trace": [f"input_guard:blocked:{reason}"],
            }
        return {
            "blocked": False,
            "message": res.text,
            "pii": res.pii,
            "trace": ["input_guard:ok" + (f":redacted={','.join(res.pii)}" if res.pii else "")],
        }

    def router(state: AgentState) -> AgentState:
        try:
            raw = deps.llm.complete(
                [Message("system", prompts.ROUTER), Message("user", state["message"])]
            ).content
            route = parse_route(raw)
        except Exception:
            route = "escalation"  # fail closed: a human takes over
        return {"route": route, "trace": [f"router:{route}"]}

    def make_agent(name: str, system: str, registry: ToolRegistry) -> Any:
        def node(state: AgentState) -> AgentState:
            try:
                run = run_agent(deps.llm, system, state["message"], registry, deps.max_tool_rounds)
            except Exception:
                run = AgentRun()
            text = run.text.strip()
            clarification = text.upper().startswith("CLARIFY:")
            if clarification:
                text = text[len("CLARIFY:") :].strip()
            return {
                "draft": text,
                "tool_results": run.tool_results,
                "rounds": run.rounds,
                "exceeded": run.exceeded,
                "clarification": clarification and not run.tool_results,
                "trace": [f"{name}:rounds={run.rounds}" + (":exceeded" if run.exceeded else "")],
            }

        return node

    def output_guard(state: AgentState) -> AgentState:
        draft = "" if state.get("exceeded") else state.get("draft", "")
        res = check_output(
            draft,
            len(state.get("tool_results", [])),
            clarification=state.get("clarification", False),
        )
        return {
            "answer": res.answer,
            "grounded": res.grounded,
            "fell_back": res.fell_back,
            "sources": _sources(state, res.cited),
            "trace": [f"output_guard:{'fallback' if res.fell_back else 'ok'}"],
        }

    g = StateGraph(AgentState)
    g.add_node("input_guard", input_guard)
    g.add_node("router", router)
    g.add_node("order_agent", make_agent("order_agent", prompts.ORDER, deps.order_tools))
    g.add_node("policy_agent", make_agent("policy_agent", prompts.POLICY, deps.policy_tools))
    g.add_node(
        "escalation_agent",
        make_agent("escalation_agent", prompts.ESCALATION, deps.handoff_tools),
    )
    g.add_node("output_guard", output_guard)

    g.add_edge(START, "input_guard")
    g.add_conditional_edges(
        "input_guard",
        lambda s: END if s.get("blocked") else "router",
        {END: END, "router": "router"},
    )
    g.add_conditional_edges(
        "router",
        lambda s: s["route"],
        {"order": "order_agent", "policy": "policy_agent", "escalation": "escalation_agent"},
    )
    for node in ("order_agent", "policy_agent", "escalation_agent"):
        g.add_edge(node, "output_guard")
    g.add_edge("output_guard", END)
    return g.compile()


__all__ = ["FALLBACK", "Deps", "build_graph", "parse_route"]
