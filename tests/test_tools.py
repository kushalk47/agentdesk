from __future__ import annotations

import json

from agentdesk.graph.agent_loop import run_agent
from agentdesk.llm.base import LLMResponse, Message, ToolCall, ToolSpec
from agentdesk.tools.base import ToolRegistry
from agentdesk.tools.handoff import handoff_tools
from agentdesk.tools.orders import order_tools


def call(name: str, **args: object) -> ToolCall:
    return ToolCall("c1", name, dict(args))


def test_order_status_ok() -> None:
    out = json.loads(
        ToolRegistry(order_tools()).execute(call("get_order_status", order_id="ORD-1002"))
    )
    assert out == {"order_id": "ORD-1002", "status": "Shipped", "eta": "2026-12-31"}


def test_order_not_found_is_a_result_not_an_exception() -> None:
    out = json.loads(
        ToolRegistry(order_tools()).execute(call("get_order_status", order_id="ORD-9999"))
    )
    assert out == {"error": "order not found"}


def test_argument_validation_errors_are_returned() -> None:
    reg = ToolRegistry(order_tools())
    bad = json.loads(reg.execute(call("get_order_status", order_id="1002; DROP TABLE")))
    assert "invalid arguments" in bad["error"]
    missing = json.loads(reg.execute(call("get_order_status")))
    assert "order_id" in missing["error"]


def test_unknown_tool() -> None:
    assert "unknown tool" in json.loads(ToolRegistry([]).execute(call("nope")))["error"]


def test_specs_expose_json_schema() -> None:
    spec = ToolRegistry(order_tools()).specs()[0]
    assert spec.parameters["required"] == ["order_id"]
    assert "pattern" in spec.parameters["properties"]["order_id"]


def test_handoff_ticket_priority() -> None:
    reg = ToolRegistry(handoff_tools())
    out = json.loads(
        reg.execute(call("create_handoff_ticket", summary="broken tent", priority="high"))
    )
    assert out["ticket_id"].startswith("TCK-") and out["expected_response"] == "4 business hours"
    assert "error" in json.loads(reg.execute(call("create_handoff_ticket", summary="")))


class Looping:
    """Asks for a tool on every call it is allowed to."""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages: list[Message], tools: list[ToolSpec] | None = None) -> LLMResponse:
        self.calls += 1
        return LLMResponse(tool_calls=(call("get_order_status", order_id="ORD-1001"),))


def test_max_tool_rounds_is_enforced() -> None:
    llm = Looping()
    run = run_agent(llm, "sys", "hi", ToolRegistry(order_tools()), max_tool_rounds=2)
    assert run.exceeded and run.rounds == 2
    assert llm.calls == 3  # two tool rounds, then one forced no-tools call
    assert [r["id"] for r in run.tool_results] == ["T1", "T2"]


def test_exceeded_run_falls_back_in_graph() -> None:
    from agentdesk.config import Settings
    from agentdesk.guards.output import FALLBACK
    from agentdesk.service import AgentDesk

    desk = AgentDesk.from_settings(Settings(max_tool_rounds=1), llm=Looping())
    res = desk.chat(
        "Where is my order ORD-1001?"
    )  # router reply is empty, so the route fails closed to escalation
    assert res.answer == FALLBACK
