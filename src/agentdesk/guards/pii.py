"""PII redaction for emails and phone numbers."""

from __future__ import annotations

import re

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# 7+ digits with optional country code, spaces, dots, dashes, parentheses.
_PHONE = re.compile(
    r"(?<![\w-])(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]?\d{3,4}[\s.-]?\d{3,4}(?!\w)"
)


def _is_phone(match: str) -> bool:
    digits = sum(c.isdigit() for c in match)
    return 7 <= digits <= 15


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Return (redacted text, kinds found)."""
    found: list[str] = []
    if _EMAIL.search(text):
        found.append("email")
        text = _EMAIL.sub("[EMAIL]", text)

    def phone_sub(m: re.Match[str]) -> str:
        if _is_phone(m.group(0)):
            if "phone" not in found:
                found.append("phone")
            return "[PHONE]"
        return m.group(0)

    text = _PHONE.sub(phone_sub, text)
    return text, found
