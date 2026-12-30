"""Deterministic, rule-based LLM used in tests, evals and the offline demo."""

from __future__ import annotations

import json
import re

from agentdesk.llm.base import LLMResponse, Message, ToolCall, ToolSpec
from agentdesk.retrieval.text import tokenize

_ORDER_ID = re.compile(r"\bORD-\d{4,}\b", re.IGNORECASE)
_ESCALATE = re.compile(
    r"\b(human|real person|agent|manager|supervisor|complaint|complain|lawyer|legal|sue|"
    r"unacceptable|furious|speak to someone|call me)\b",
    re.IGNORECASE,
)
_ORDER = re.compile(
    r"\b(ORD-\d+|where is my|track(ing)?|has it shipped|order status|status of|"
    r"when will (it|my order|my package) arrive)\b",
    re.IGNORECASE,
)
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "do",
        "does",
        "did",
        "can",
        "i",
        "you",
        "we",
        "my",
        "me",
        "to",
        "of",
        "for",
        "on",
        "in",
        "at",
        "and",
        "or",
        "it",
        "what",
        "how",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "there",
        "this",
        "that",
        "these",
        "those",
        "be",
        "been",
        "with",
        "from",
        "by",
        "about",
        "if",
        "as",
        "your",
        "our",
        "any",
        "have",
        "has",
        "had",
        "get",
        "just",
        "please",
    ]
)


def _tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in _STOPWORDS and len(t) > 2}


def _last(messages: list[Message], role: str) -> Message | None:
    for m in reversed(messages):
        if m.role == role:
            return m
    return None


def _first_user(messages: list[Message]) -> str:
    for m in messages:
        if m.role == "user":
            return m.content
    return ""


class FakeLLM:
    """Implements the LLM protocol with keyword rules and extractive answers."""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages: list[Message], tools: list[ToolSpec] | None = None) -> LLMResponse:
        self.calls += 1
        system = messages[0].content if messages and messages[0].role == "system" else ""
        user = _first_user(messages)
        if "[[role:router]]" in system:
            return LLMResponse(content=self._route(user))
        if "[[role:order]]" in system:
            return self._order(messages, user)
        if "[[role:policy]]" in system:
            return self._policy(messages, user)
        if "[[role:escalation]]" in system:
            return self._escalation(messages, user)
        return LLMResponse(content="I do not know.")

    @staticmethod
    def _route(text: str) -> str:
        if _ESCALATE.search(text):
            return "escalation"
        if _ORDER.search(text):
            return "order"
        return "policy"

    @staticmethod
    def _call(name: str, args: dict[str, object], n: int) -> LLMResponse:
        return LLMResponse(tool_calls=(ToolCall(id=f"call_{n}", name=name, arguments=args),))

    def _order(self, messages: list[Message], user: str) -> LLMResponse:
        tool_msgs = [m for m in messages if m.role == "tool"]
        m = _ORDER_ID.search(user)
        if m is None:
            return LLMResponse(content="CLARIFY: Could you share your order number (ORD-1234)?")
        order_id = m.group(0).upper()
        wants_tracking = bool(re.search(r"track", user, re.IGNORECASE))
        if not tool_msgs:
            return self._call("get_order_status", {"order_id": order_id}, 1)
        names = {t.name for t in tool_msgs}
        if wants_tracking and "get_shipment_tracking" not in names:
            return self._call("get_shipment_tracking", {"order_id": order_id}, 2)
        parts: list[str] = []
        for i, t in enumerate(tool_msgs, start=1):
            data = json.loads(t.content)
            if "error" in data:
                parts.append(f"I could not find that order ({data['error']}) [T{i}].")
            elif t.name == "get_order_status":
                parts.append(
                    f"Order {data['order_id']} is {data['status']}"
                    f" and the estimated delivery is {data['eta'] or 'not yet available'} [T{i}]."
                )
            else:
                last = data["events"][-1] if data["events"] else "no scan events yet"
                parts.append(f"Latest tracking update: {last} [T{i}].")
        return LLMResponse(content=" ".join(parts))

    def _policy(self, messages: list[Message], user: str) -> LLMResponse:
        tool_msgs = [m for m in messages if m.role == "tool"]
        if not tool_msgs:
            return self._call("search_policies", {"query": user, "top_k": 3}, 1)
        data = json.loads(tool_msgs[-1].content)
        query = _tokens(user)
        best_text, best_score = "", 0.0
        for hit in data.get("results", []):
            first, _, body = hit["text"].partition("\n")  # first line is the section heading
            for sentence in re.split(r"(?<=[.!?])\s+", body.replace("\n", " ")):
                s_tokens = _tokens(sentence)
                total = len(query & (s_tokens | _tokens(first)))
                if total >= 2 and total > best_score:  # ties keep the earliest sentence
                    best_text, best_score = sentence.strip(), total
        if not best_text:
            return LLMResponse(content="I do not have that information in our policies.")
        return LLMResponse(content=f"{best_text} [T1]")

    def _escalation(self, messages: list[Message], user: str) -> LLMResponse:
        tool_msgs = [m for m in messages if m.role == "tool"]
        if not tool_msgs:
            return self._call(
                "create_handoff_ticket", {"summary": user[:200], "priority": "normal"}, 1
            )
        data = json.loads(tool_msgs[-1].content)
        return LLMResponse(
            content=(
                f"I have passed this to a human agent. Your ticket is {data['ticket_id']} "
                f"and the team will reply within {data['expected_response']} [T1]."
            )
        )
