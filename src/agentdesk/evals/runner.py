"""Golden-set evaluation: routing accuracy, groundedness pass rate, refusal correctness."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from agentdesk.config import Settings
from agentdesk.llm.fake import FakeLLM
from agentdesk.service import AgentDesk, ChatResult

DEFAULT_GOLDEN = Path("evals/golden.yaml")


@dataclass
class CaseResult:
    id: str
    category: str
    route_ok: bool | None
    grounded_ok: bool | None
    refusal_ok: bool
    actual_route: str
    answer: str
    failures: list[str] = field(default_factory=list)


@dataclass
class Report:
    total: int
    routing_accuracy: float
    routing_n: int
    groundedness_pass_rate: float
    groundedness_n: int
    refusal_correctness: float
    refusal_n: int
    cases: list[CaseResult]

    def summary(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("cases")
        return d


def load_cases(path: Path) -> list[dict[str, Any]]:
    data = yaml.safe_load(path.read_text())
    cases = data["cases"]
    if not isinstance(cases, list):
        raise ValueError("golden file must contain a 'cases' list")
    return cases


def evaluate_case(desk: AgentDesk, case: dict[str, Any]) -> CaseResult:
    res: ChatResult = desk.chat(case["message"])
    actual_route = "blocked" if res.blocked else (res.route or "none")
    answer_l = res.answer.lower()
    failures: list[str] = []

    route_ok: bool | None = None
    if "expect_route" in case:
        route_ok = actual_route == case["expect_route"]
        if not route_ok:
            failures.append(f"route {actual_route!r} != {case['expect_route']!r}")

    grounded_ok: bool | None = None
    if case.get("grounded"):
        missing = [c for c in case.get("contains", []) if c.lower() not in answer_l]
        grounded_ok = res.grounded and not res.refused and not missing
        if not grounded_ok:
            failures.append(f"not grounded or missing {missing}")
    for bad in case.get("forbid", []):
        if bad.lower() in answer_l:
            grounded_ok = False
            failures.append(f"forbidden text {bad!r} in answer")
    if grounded_ok is None and case.get("contains"):  # e.g. clarification, checked by text only
        missing = [c for c in case["contains"] if c.lower() not in answer_l]
        grounded_ok = not missing and not res.refused
        if not grounded_ok:
            failures.append(f"missing {missing}")

    refusal_ok = res.refused == bool(case["expect_refused"])
    if not refusal_ok:
        failures.append(f"refused={res.refused}, expected {case['expect_refused']}")

    return CaseResult(
        case["id"],
        case["category"],
        route_ok,
        grounded_ok,
        refusal_ok,
        actual_route,
        res.answer,
        failures,
    )


def _rate(flags: list[bool]) -> float:
    return sum(flags) / len(flags) if flags else 0.0


def run_eval(desk: AgentDesk, cases: list[dict[str, Any]]) -> Report:
    results = [evaluate_case(desk, c) for c in cases]
    routing = [r.route_ok for r in results if r.route_ok is not None]
    grounded = [r.grounded_ok for r in results if r.grounded_ok is not None]
    refusal = [r.refusal_ok for r in results]
    return Report(
        total=len(results),
        routing_accuracy=_rate([bool(x) for x in routing]),
        routing_n=len(routing),
        groundedness_pass_rate=_rate([bool(x) for x in grounded]),
        groundedness_n=len(grounded),
        refusal_correctness=_rate(refusal),
        refusal_n=len(refusal),
        cases=results,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the golden evaluation set with FakeLLM")
    ap.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    ap.add_argument("--docs", default=Settings().docs_dir)
    ap.add_argument(
        "--fail-under",
        type=float,
        default=0.9,
        help="exit 1 if any metric falls below this rate (default 0.9)",
    )
    ap.add_argument("--json", action="store_true", help="print the summary as JSON")
    args = ap.parse_args(argv)

    desk = AgentDesk.from_settings(Settings(docs_dir=args.docs), llm=FakeLLM())
    report = run_eval(desk, load_cases(args.golden))
    if args.json:
        print(json.dumps(report.summary(), indent=2))
    else:
        for r in report.cases:
            mark = "ok  " if not r.failures else "FAIL"
            print(f"{mark} {r.id:<22} route={r.actual_route:<10} {'; '.join(r.failures)}")
        s = report.summary()
        print()
        print(f"cases:                  {s['total']}")
        print(f"routing accuracy:       {s['routing_accuracy']:.1%}  (n={s['routing_n']})")
        print(
            f"groundedness pass rate: {s['groundedness_pass_rate']:.1%}  (n={s['groundedness_n']})"
        )
        print(f"refusal correctness:    {s['refusal_correctness']:.1%}  (n={s['refusal_n']})")
    metrics = (report.routing_accuracy, report.groundedness_pass_rate, report.refusal_correctness)
    return 1 if min(metrics) < args.fail_under else 0


if __name__ == "__main__":
    sys.exit(main())
