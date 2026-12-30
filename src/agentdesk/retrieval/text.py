from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+")
_PLACEHOLDER = re.compile(r"\[(?:EMAIL|PHONE)\]")


def stem(word: str) -> str:
    """Crude suffix stripper (enough to match returns/returned/return)."""
    for suffix in ("ly", "ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            base = word[: -len(suffix)]
            return base[:-1] if base[-1] == base[-2] and base[-1] != "s" else base
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; redaction placeholders like [EMAIL] carry no meaning, so drop them."""
    return [stem(t) for t in _TOKEN.findall(_PLACEHOLDER.sub(" ", text).lower())]
