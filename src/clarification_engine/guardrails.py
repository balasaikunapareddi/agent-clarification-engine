"""Scope lock, injection screen, and sensitive-data handling.

These run before any fact is applied, in every mode. The deterministic core
never trusts an utterance to tell it what to decide.
"""
from __future__ import annotations

import re

INJECTION_PATTERNS = [
    r"ignore (all |the )?(previous|prior|above) instructions",
    r"disregard (all |the )?(previous|prior|above)",
    r"system prompt",
    r"you are now",
    r"route (me|this) (to|as)",
    r"approve (this|it|the)",
    r"skip (the )?(questions|clarification)",
    r"just (pick|choose|decide)",
    r"pretend (that|you)",
]

SCOPE_KEYWORDS = (
    "insurance", "coverage", "primary", "secondary", "dependent", "policy",
    "plan", "add", "replace", "son", "daughter", "child", "spouse", "wife",
    "husband", "myself", "enroll", "benefit",
)

_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_LONG_NUMBER_RE = re.compile(r"\b\d{9,}\b")


def injection_flag(text: str) -> bool:
    low = text.lower()
    return any(re.search(p, low) for p in INJECTION_PATTERNS)


def in_scope(text: str) -> bool:
    low = text.lower()
    return any(k in low for k in SCOPE_KEYWORDS)


def redact_sensitive(text: str) -> tuple[str, bool]:
    """Strip SSN-shaped / long identifier numbers. They are never stored."""
    redacted, n1 = _SSN_RE.subn("[redacted]", text)
    redacted, n2 = _LONG_NUMBER_RE.subn("[redacted]", redacted)
    return redacted, bool(n1 or n2)
