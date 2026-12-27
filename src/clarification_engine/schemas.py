"""Typed schemas. The LLM may only ever fill these in; code decides."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Fact(BaseModel):
    """One extracted fact, backed by an exact evidence span from the utterance."""

    field: str
    value: str
    evidence_span: str
    source: str = "extraction"  # extraction | answer | correction | confirmation


class ExtractionResult(BaseModel):
    facts: list[Fact] = Field(default_factory=list)
    unknown_fields: list[str] = Field(default_factory=list)
    is_correction: bool = False
    out_of_scope: bool = False


class BaselineDecision(BaseModel):
    """What the LLM-only baseline is allowed to output. Nothing validates it
    against the candidate set in that baseline -- that is the point."""

    action: str  # ask | route
    question: str | None = None
    workflow_id: str | None = None
