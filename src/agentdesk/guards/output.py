"""Output guard: answers must cite retrieved sources or tool results, else fall back."""

from __future__ import annotations

import re
from dataclasses import dataclass

from agentdesk.guards.pii import redact_pii

FALLBACK = "I don't know. I can connect you with a human agent if you'd like."
_CITATION = re.compile(r"\[T(\d+)\]")


@dataclass
class OutputGuardResult:
    answer: str
    grounded: bool
    cited: list[int]
    fell_back: bool


def check_output(
    answer: str, n_tool_results: int, *, clarification: bool = False
) -> OutputGuardResult:
    """Pass only if the answer cites at least one existing tool result and cites none that
    do not exist. Clarifying questions carry no claims and are allowed through. Fail closed."""
    try:
        text = (answer or "").strip()
        if clarification and text:
            clean, _ = redact_pii(text)
            return OutputGuardResult(clean, grounded=False, cited=[], fell_back=False)
        cited = sorted({int(n) for n in _CITATION.findall(text)})
        valid = bool(cited) and all(1 <= n <= n_tool_results for n in cited)
        if not valid:
            return OutputGuardResult(FALLBACK, grounded=False, cited=[], fell_back=True)
        clean, _ = redact_pii(text)
        return OutputGuardResult(clean, grounded=True, cited=cited, fell_back=False)
    except Exception:
        return OutputGuardResult(FALLBACK, grounded=False, cited=[], fell_back=True)
