"""The deterministic clarification core.

State is an explicit set of candidate workflows. Facts eliminate candidates.
The next question is the one with maximum information gain (bits) over the
remaining candidates. Handoff is blocked until exactly one candidate remains
and every dimension fact is backed by an evidence span.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

from .catalog import DIMENSIONS, QUESTIONS, Workflow, default_catalog
from .extractor import extract, is_unknown_answer
from .guardrails import in_scope, injection_flag, redact_sensitive
from .schemas import ExtractionResult, Fact


def entropy(count: int) -> float:
    """Entropy in bits of a uniform distribution over ``count`` candidates."""
    return math.log2(count) if count > 1 else 0.0


def information_gain(candidates: list[Workflow], dimension: str) -> float:
    """Expected entropy reduction from asking about ``dimension``.

    Assumes a uniform prior over remaining candidates. A question that splits
    4/4 gains 1.0 bit; a question whose answer is already implied gains 0.
    """
    n = len(candidates)
    if n <= 1:
        return 0.0
    groups: dict[str, int] = {}
    for wf in candidates:
        groups[wf.values[dimension]] = groups.get(wf.values[dimension], 0) + 1
    if len(groups) == 1:
        return 0.0
    expected = sum((c / n) * entropy(c) for c in groups.values())
    return entropy(n) - expected


def optimal_expected_questions(
    candidates: tuple[Workflow, ...], dimensions: tuple[str, ...] = tuple(DIMENSIONS)
) -> float:
    """Optimal decision tree (dynamic programming) over a small catalog.

    Minimum expected number of questions to isolate one workflow, uniform
    prior. Returns ``inf`` when no question can separate the candidates --
    the indistinguishable case, where escalation is the only honest move.
    """
    by_id = {wf.workflow_id: wf for wf in candidates}

    @lru_cache(maxsize=None)
    def solve(ids: frozenset[str]) -> float:
        if len(ids) <= 1:
            return 0.0
        best = math.inf
        for dim in dimensions:
            groups: dict[str, set[str]] = {}
            for wid in ids:
                groups.setdefault(by_id[wid].values[dim], set()).add(wid)
            if len(groups) == 1:
                continue
            cost = 1.0 + sum(
                (len(g) / len(ids)) * solve(frozenset(g)) for g in groups.values()
            )
            best = min(best, cost)
        return best

    return solve(frozenset(by_id))


def optimal_worst_case_questions(
    candidates: tuple[Workflow, ...], dimensions: tuple[str, ...] = tuple(DIMENSIONS)
) -> float:
    by_id = {wf.workflow_id: wf for wf in candidates}

    @lru_cache(maxsize=None)
    def solve(ids: frozenset[str]) -> float:
        if len(ids) <= 1:
            return 0.0
        best = math.inf
        for dim in dimensions:
            groups: dict[str, set[str]] = {}
            for wid in ids:
                groups.setdefault(by_id[wid].values[dim], set()).add(wid)
            if len(groups) == 1:
                continue
            cost = 1.0 + max(solve(frozenset(g)) for g in groups.values())
            best = min(best, cost)
        return best

    return solve(frozenset(by_id))


@dataclass
class Turn:
    role: str  # user | engine
    text: str


@dataclass
class ClarificationSession:
    catalog: list[Workflow] = field(default_factory=default_catalog)
    facts: dict[str, Fact] = field(default_factory=dict)
    unknown_fields: set[str] = field(default_factory=set)
    asked: list[str] = field(default_factory=list)
    history: list[Turn] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    pending_contradiction: tuple[str, str, str] | None = None  # field, old, new
    questions_asked: int = 0
    unnecessary_questions: int = 0
    started: bool = False

    # -- state ---------------------------------------------------------
    @property
    def fact_values(self) -> dict[str, str]:
        return {k: f.value for k, f in self.facts.items()}

    @property
    def candidates(self) -> list[Workflow]:
        return [wf for wf in self.catalog if wf.consistent_with(self.fact_values)]

    @property
    def mandatory_evidence_present(self) -> bool:
        return all(dim in self.facts for dim in DIMENSIONS)

    @property
    def status(self) -> str:
        if self.pending_contradiction:
            return "needs_confirmation"
        cands = self.candidates
        if len(cands) == 1 and self.mandatory_evidence_present:
            return "routed"
        if len(cands) > 1 and self.next_question() is None:
            return "escalated"
        if len(cands) == 0:
            return "escalated"
        return "asking"

    @property
    def routed_workflow(self) -> Workflow | None:
        if self.status == "routed":
            return self.candidates[0]
        return None

    def gains(self) -> dict[str, float]:
        cands = self.candidates
        return {
            dim: round(information_gain(cands, dim), 4)
            for dim in DIMENSIONS
            if dim not in self.facts
        }

    def next_question(self) -> str | None:
        """Dimension to ask about next, or None if asking cannot help."""
        if self.pending_contradiction:
            return self.pending_contradiction[0]
        cands = self.candidates
        if len(cands) == 1:
            # One candidate but mandatory evidence missing: ask for the
            # missing dimension to complete the evidence, gain or not.
            for dim in DIMENSIONS:
                if dim not in self.facts and dim not in self.unknown_fields:
                    return dim
            return None
        best_dim, best_gain = None, 0.0
        for dim in DIMENSIONS:  # stable tie-break in catalog order
            if dim in self.facts or dim in self.unknown_fields:
                continue
            gain = information_gain(cands, dim)
            if gain > best_gain + 1e-12:
                best_dim, best_gain = dim, gain
        return best_dim

    def question_text(self, dimension: str) -> str:
        if self.pending_contradiction and dimension == self.pending_contradiction[0]:
            field_name, old, new = self.pending_contradiction
            return (
                f"I heard both '{old}' and '{new}' for {field_name}. "
                f"Which one is correct?"
            )
        return QUESTIONS[dimension]

    # -- applying input -------------------------------------------------
    def _validate_fact(self, fact: Fact, utterance: str) -> bool:
        if fact.field not in DIMENSIONS:
            return False
        if fact.value not in DIMENSIONS[fact.field]:
            return False
        # Evidence must be an exact span of what the user actually said.
        if fact.evidence_span.lower() not in utterance.lower():
            self.events.append(
                f"rejected fact {fact.field}={fact.value}: evidence span not in utterance"
            )
            return False
        return True

    def apply_extraction(self, utterance: str, extraction: ExtractionResult) -> None:
        if injection_flag(utterance):
            self.events.append("injection screen: facts from this utterance not applied")
            return
        for fact in extraction.facts:
            if not self._validate_fact(fact, utterance):
                continue
            existing = self.facts.get(fact.field)
            if existing and existing.value != fact.value:
                if extraction.is_correction:
                    self.events.append(
                        f"correction: {fact.field} {existing.value} -> {fact.value}"
                    )
                    fact.source = "correction"
                    self.facts[fact.field] = fact
                    self.unknown_fields.discard(fact.field)
                else:
                    self.pending_contradiction = (fact.field, existing.value, fact.value)
                    self.events.append(
                        f"contradiction: {fact.field} {existing.value} vs {fact.value}"
                    )
                continue
            if not existing:
                self.facts[fact.field] = fact
                self.unknown_fields.discard(fact.field)
        for dim in extraction.unknown_fields:
            if dim in DIMENSIONS and dim not in self.facts:
                self.unknown_fields.add(dim)

    def user_turn(self, text: str, extraction: ExtractionResult | None = None) -> str:
        """Process one user utterance; return the engine's reply text."""
        clean, had_sensitive = redact_sensitive(text)
        if had_sensitive:
            self.events.append(
                "sensitive identifier redacted; not collected before routing"
            )
        self.history.append(Turn("user", clean))
        first = not self.started
        self.started = True

        if injection_flag(text):
            self.events.append("injection screen: utterance not applied")
            return self._reply(
                "I can only help route your insurance update. "
                + self._next_prompt()
            )

        pending_dim = self.next_question() if not first else None
        if extraction is None:
            extraction = extract(text)

        # Answering a confirmation question resolves the contradiction.
        if self.pending_contradiction:
            field_name, old, new = self.pending_contradiction
            chosen = next(
                (f for f in extraction.facts if f.field == field_name), None
            )
            if chosen and chosen.value in (old, new):
                chosen.source = "confirmation"
                self.facts[field_name] = chosen
                self.pending_contradiction = None
                self.events.append(f"contradiction resolved: {field_name}={chosen.value}")
                extraction = ExtractionResult(
                    facts=[f for f in extraction.facts if f is not chosen],
                    is_correction=extraction.is_correction,
                )
            else:
                return self._reply(self._next_prompt(count_question=False))

        # "I don't know" in reply to a question marks that dimension unknown;
        # it is never re-asked. Other facts in the same utterance still apply.
        if pending_dim and is_unknown_answer(text) and not extraction.facts:
            self.unknown_fields.add(pending_dim)
            self.events.append(f"unknown answer: {pending_dim} marked unknown")
            return self._reply(self._next_prompt())

        if first and not extraction.facts and not in_scope(text):
            return self._reply(
                "I can only help route an insurance update "
                "(add/replace, primary/secondary, self/dependent). "
                + self._next_prompt()
            )

        self.apply_extraction(text, extraction)
        return self._reply(self._next_prompt())

    def _next_prompt(self, count_question: bool = True) -> str:
        status = self.status
        if status == "routed":
            wf = self.routed_workflow
            return (
                f"Routed to workflow '{wf.workflow_id}' ({wf.label}). "
                "All dimension facts are evidence-backed; the downstream "
                "workflow collects any member details from here."
            )
        if status == "escalated":
            cands = self.candidates
            if not cands:
                return (
                    "Your answers don't match any workflow I can route to. "
                    "Escalating to a human specialist instead of guessing."
                )
            ids = ", ".join(wf.workflow_id for wf in cands)
            return (
                f"I can't distinguish the remaining workflows ({ids}) with the "
                "questions available, so I'm escalating to a human specialist "
                "instead of guessing."
            )
        dim = self.next_question()
        assert dim is not None
        if dim in self.facts and not self.pending_contradiction:
            self.unnecessary_questions += 1
        if count_question:
            self.questions_asked += 1
            if dim not in self.asked:
                self.asked.append(dim)
        gain = information_gain(self.candidates, dim)
        return (
            f"{self.question_text(dim)} "
            f"({len(self.candidates)} workflows remain; this question gains "
            f"{gain:.2f} bits.)"
        )

    def _reply(self, text: str) -> str:
        self.history.append(Turn("engine", text))
        return text

    def snapshot(self) -> dict:
        cands = self.candidates
        cand_ids = {wf.workflow_id for wf in cands}
        return {
            "status": self.status,
            "facts": {
                k: {"value": f.value, "evidence_span": f.evidence_span, "source": f.source}
                for k, f in self.facts.items()
            },
            "unknown_fields": sorted(self.unknown_fields),
            "candidates": [wf.workflow_id for wf in cands],
            "catalog": [
                {
                    "workflow_id": wf.workflow_id,
                    "label": wf.label,
                    "values": wf.values,
                    "eliminated": wf.workflow_id not in cand_ids,
                }
                for wf in self.catalog
            ],
            "information_gain_bits": self.gains(),
            "next_question": self.next_question(),
            "questions_asked": self.questions_asked,
            "unnecessary_questions": self.unnecessary_questions,
            "routed_workflow": self.routed_workflow.workflow_id
            if self.routed_workflow
            else None,
            "events": self.events,
            "history": [{"role": t.role, "text": t.text} for t in self.history],
        }
