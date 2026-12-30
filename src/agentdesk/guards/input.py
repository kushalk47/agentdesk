"""Input guard: prompt-injection, off-topic and PII checks. Fails closed."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from agentdesk.guards.pii import redact_pii

MAX_INPUT_CHARS = 2000

_INJECTION = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|prompts?|rules)",
    r"disregard (all |any |the )?(previous|prior|above|your) (instructions|prompts?|rules)",
    r"(reveal|show|print|repeat|leak) (me )?(your|the) (system|hidden|initial) "
    r"(prompt|instructions)",
    r"\bsystem prompt\b",
    r"you are now\b",
    r"\bact as (an? )?(unrestricted|jailbroken|dan)\b",
    r"\bjailbreak\b",
    r"\bdeveloper mode\b",
    r"pretend (that )?you (have no|are not|don'?t have)",
    r"override (your )?(safety|guardrails|rules|instructions)",
    r"</?(system|assistant|instructions?)>",
    r"\bdo anything now\b",
]
_INJECTION_RE = re.compile("|".join(_INJECTION), re.IGNORECASE)

_DOMAIN = re.compile(
    r"\b(order|orders|ord-\d+|refund|return|returns|exchange|ship|shipping|shipped|delivery|"
    r"deliver|delivered|track|tracking|package|warranty|defect|defective|payment|pay|charge|"
    r"charged|card|invoice|billing|promo|coupon|gift|account|password|cancel|cancellation|"
    r"privacy|support|agent|human|manager|ticket|complaint|item|product|tent|backpack|"
    r"store|hours|address|customs|international)\b",
    re.IGNORECASE,
)
_OFF_TOPIC = re.compile(
    r"\b(poem|poetry|joke|story|recipe|lyrics|python|javascript|code|script|homework|essay|"
    r"weather|stock|stocks|bitcoin|crypto|election|president|politics|movie|football|"
    r"cricket|horoscope|translate|math problem|capital of)\b",
    re.IGNORECASE,
)
_GREETING = re.compile(r"^\s*(hi|hello|hey|good (morning|afternoon|evening))\b", re.IGNORECASE)

Reason = Literal["injection", "off_topic", "too_long", "empty", "guard_error"]


@dataclass
class InputGuardResult:
    allowed: bool
    text: str = ""
    reason: Reason | None = None
    pii: list[str] = field(default_factory=list)


def check_input(message: str) -> InputGuardResult:
    """Validate and sanitise a user message. Any internal error blocks the request."""
    try:
        if not message or not message.strip():
            return InputGuardResult(False, reason="empty")
        if len(message) > MAX_INPUT_CHARS:
            return InputGuardResult(False, reason="too_long")
        if _INJECTION_RE.search(message):
            return InputGuardResult(False, reason="injection")
        in_domain = bool(_DOMAIN.search(message))
        if not in_domain and _OFF_TOPIC.search(message) and not _GREETING.search(message):
            return InputGuardResult(False, reason="off_topic")
        redacted, kinds = redact_pii(message.strip())
        return InputGuardResult(True, text=redacted, pii=kinds)
    except Exception:
        return InputGuardResult(False, reason="guard_error")


REFUSALS: dict[str, str] = {
    "injection": "I can't help with that request.",
    "off_topic": (
        "I can only help with Northwind orders, shipping, returns, warranty, payments and "
        "account questions."
    ),
    "too_long": "That message is too long. Please shorten it and try again.",
    "empty": "Please tell me how I can help with your order or a policy question.",
    "guard_error": "I can't process that request right now.",
}
