"""Deterministic fact extractor used by the benchmark and the offline UI mode.

Every fact carries the exact substring that evidences it. The live mode swaps
this for Gemini extraction into the same typed schema; the engine downstream
is identical either way, and it re-validates every evidence span.
"""
from __future__ import annotations

import re

from .schemas import ExtractionResult, Fact

# (field, value, regex) -- dependent patterns run before self patterns so
# "my son's insurance" is never read as "my insurance".
_PATTERNS: list[tuple[str, str, str]] = [
    ("subject", "dependent", r"\b(my )?(son|daughter|child|kid|dependent|wife|husband|spouse)\b"),
    ("subject", "dependent", r"\bfor (my|a) dependent\b"),
    ("subject", "self", r"\b(for myself|my own|for me)\b"),
    ("subject", "self", r"\bmy (primary |secondary )?(insurance|coverage|plan|policy)\b"),
    ("subject", "self", r"^\s*(self|myself)\b"),
    ("subject", "dependent", r"^\s*dependent\b"),
    ("action", "replace", r"\b(replace|replacing|swap|switch|switching)\b"),
    ("action", "add", r"\b(add|adding|enroll in additional|additional coverage)\b"),
    ("action", "replace", r"^\s*replace\b"),
    ("action", "add", r"^\s*add\b"),
    ("coverage", "primary", r"\bprimary\b"),
    ("coverage", "secondary", r"\bsecondary\b"),
]

_UNKNOWN_RE = re.compile(r"\b(i don'?t know|not sure|no idea|unknown|unsure)\b", re.I)
_CORRECTION_RE = re.compile(
    r"\b(actually|sorry|correction|instead|i meant|change that|not that)\b", re.I
)
_NEGATION_RE = re.compile(r"\b(not|no longer|isn'?t|never)\s+$", re.I)


def extract(text: str) -> ExtractionResult:
    facts: list[Fact] = []
    seen_fields: dict[str, str] = {}
    for field_name, value, pattern in _PATTERNS:
        for match in re.finditer(pattern, text, re.I):
            span = match.group(0)
            effective = value
            # "not primary" means secondary; only coverage inverts cleanly.
            prefix = text[max(0, match.start() - 12):match.start()]
            if field_name == "coverage" and _NEGATION_RE.search(prefix):
                effective = "secondary" if value == "primary" else "primary"
            if field_name in seen_fields and seen_fields[field_name] == effective:
                continue
            # A second, different value for the same field is kept: the engine
            # treats it as a contradiction to confirm, not a silent overwrite.
            seen_fields[field_name] = effective
            facts.append(Fact(field=field_name, value=effective, evidence_span=span))
    return ExtractionResult(
        facts=facts,
        is_correction=bool(_CORRECTION_RE.search(text)),
    )


def is_unknown_answer(text: str) -> bool:
    return bool(_UNKNOWN_RE.search(text))
