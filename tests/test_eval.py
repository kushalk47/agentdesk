from __future__ import annotations

from pathlib import Path

from agentdesk.evals.runner import load_cases, run_eval
from agentdesk.service import AgentDesk


def test_golden_set_has_expected_shape() -> None:
    cases = load_cases(Path("evals/golden.yaml"))
    assert len(cases) >= 25
    assert len({c["id"] for c in cases}) == len(cases)
    assert {"grounded", "routing", "refusal", "injection"} <= {c["category"] for c in cases}


def test_golden_run_meets_floor(desk: AgentDesk) -> None:
    report = run_eval(desk, load_cases(Path("evals/golden.yaml")))
    assert report.routing_accuracy == 1.0
    assert report.refusal_correctness == 1.0
    assert report.groundedness_pass_rate >= 0.9
