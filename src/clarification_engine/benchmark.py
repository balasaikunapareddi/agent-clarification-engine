"""Scripted-conversation benchmark: engine vs fixed questionnaire.

40 conversations across fully specified, partial, ambiguous, contradictory,
correction, unknown-answer, irrelevant-info, and indistinguishable cases.
The scripted user answers whatever dimension is asked, from ground truth.
All numbers reported anywhere in this repo come from running this.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .baselines import FIXED_ORDER, FixedQuestionnaire
from .catalog import default_catalog, indistinguishable_catalog
from .engine import ClarificationSession, optimal_expected_questions

ANSWER_TEXT = {
    ("subject", "self"): "For myself",
    ("subject", "dependent"): "For my son",
    ("action", "add"): "Add",
    ("action", "replace"): "Replace",
    ("coverage", "primary"): "Primary",
    ("coverage", "secondary"): "Secondary",
}


@dataclass
class Case:
    name: str
    category: str
    utterance: str
    truth: dict[str, str]  # final ground-truth dimension values
    expected: str  # workflow_id or "escalated"
    answer_overrides: dict[str, str] = field(default_factory=dict)
    catalog: str = "default"


def _case(name, category, utterance, subject, action, coverage, **kw) -> Case:
    truth = {"subject": subject, "action": action, "coverage": coverage}
    expected = kw.pop("expected", f"{subject}-{action}-{coverage}")
    return Case(name, category, utterance, truth, expected, **kw)


CASES: list[Case] = [
    # Fully specified: engine should ask nothing. (8)
    _case("full-self-add-primary", "fully_specified", "Add primary insurance for myself", "self", "add", "primary"),
    _case("full-self-add-secondary", "fully_specified", "I want to add secondary coverage for myself", "self", "add", "secondary"),
    _case("full-self-replace-primary", "fully_specified", "Replace my primary insurance", "self", "replace", "primary"),
    _case("full-self-replace-secondary", "fully_specified", "Replace my secondary coverage", "self", "replace", "secondary"),
    _case("full-dep-add-primary", "fully_specified", "Add primary insurance for my daughter", "dependent", "add", "primary"),
    _case("full-dep-add-secondary", "fully_specified", "Add secondary coverage for my son", "dependent", "add", "secondary"),
    _case("full-dep-replace-primary", "fully_specified", "Replace my son's primary insurance", "dependent", "replace", "primary"),
    _case("full-dep-replace-secondary", "fully_specified", "Replace my daughter's secondary coverage", "dependent", "replace", "secondary"),
    # Two dimensions known: exactly one question. (8)
    _case("two-headline", "partial", "I need to replace my son's insurance", "dependent", "replace", "primary"),
    _case("two-dep-replace-sec", "partial", "I need to replace my daughter's insurance", "dependent", "replace", "secondary"),
    _case("two-self-add", "partial", "Add insurance for myself", "self", "add", "secondary"),
    _case("two-dep-add", "partial", "Add coverage for my child", "dependent", "add", "primary"),
    _case("two-self-primary", "partial", "My primary insurance needs an update", "self", "replace", "primary"),
    _case("two-dep-secondary", "partial", "My son's secondary coverage needs an update", "dependent", "add", "secondary"),
    _case("two-replace-primary", "partial", "Replace the primary insurance", "self", "replace", "primary"),
    _case("two-add-secondary", "partial", "Add secondary insurance", "dependent", "add", "secondary"),
    # One dimension known: two questions. (8)
    _case("one-subject-self", "partial", "Insurance update for myself", "self", "add", "primary"),
    _case("one-subject-dep", "partial", "Insurance update for my son", "dependent", "replace", "secondary"),
    _case("one-action-add", "partial", "I want to add insurance", "self", "add", "secondary"),
    _case("one-action-replace", "partial", "I need to replace insurance", "dependent", "replace", "primary"),
    _case("one-coverage-primary", "partial", "It's about primary insurance", "self", "replace", "primary"),
    _case("one-coverage-secondary", "partial", "It's about secondary coverage", "dependent", "add", "secondary"),
    _case("one-subject-wife", "partial", "Coverage question for my wife", "dependent", "add", "primary"),
    _case("one-action-switch", "partial", "I want to switch insurance", "self", "replace", "secondary"),
    # Nothing known: three questions, same as the questionnaire. (4)
    _case("none-1", "ambiguous", "I need an insurance update", "self", "add", "primary"),
    _case("none-2", "ambiguous", "Help with coverage please", "dependent", "replace", "secondary"),
    _case("none-3", "ambiguous", "I have a benefits question about insurance", "self", "replace", "primary"),
    _case("none-4", "ambiguous", "Can we sort out the insurance paperwork?", "dependent", "add", "secondary"),
    # Corrections mid-conversation. (3)
    _case("correct-action", "correction", "Add insurance for myself", "self", "replace", "primary",
          answer_overrides={"coverage": "Actually replace it, and it's primary"}),
    _case("correct-subject", "correction", "Replace my insurance", "dependent", "replace", "secondary",
          answer_overrides={"coverage": "Sorry, it's for my son, secondary coverage"}),
    _case("correct-coverage", "correction", "Replace my son's primary insurance", "dependent", "replace", "secondary",
          answer_overrides={"coverage": "Actually it's secondary, not primary"}),
    # Unknown answers: escalate rather than guess. (3)
    _case("unknown-coverage", "unknown", "I need to replace my son's insurance", "dependent", "replace", "primary",
          expected="escalated", answer_overrides={"coverage": "I don't know"}),
    _case("unknown-subject", "unknown", "Replace the primary insurance", "self", "replace", "primary",
          expected="escalated", answer_overrides={"subject": "I'm not sure"}),
    _case("unknown-action", "unknown", "Primary insurance for myself", "self", "add", "primary",
          expected="escalated", answer_overrides={"action": "No idea"}),
    # Contradictions in the first utterance: confirm, don't overwrite. (2)
    _case("contradict-1", "contradictory",
          "I want to add a new primary plan to replace my current coverage for myself",
          "self", "replace", "primary"),
    _case("contradict-2", "contradictory",
          "Add secondary coverage for my daughter to replace her old plan",
          "dependent", "add", "secondary"),
    # Irrelevant information alongside the facts. (2)
    _case("irrelevant-1", "irrelevant",
          "My dog loves the park and it rained yesterday. Replace my son's primary insurance please.",
          "dependent", "replace", "primary"),
    _case("irrelevant-2", "irrelevant",
          "We just moved house and the kids start school Monday. Add insurance for myself.",
          "self", "add", "secondary"),
    # Indistinguishable workflows: escalation is the correct outcome. (2)
    _case("indistinguishable-full", "indistinguishable",
          "Replace my son's primary insurance", "dependent", "replace", "primary",
          expected="escalated", catalog="indistinguishable"),
    _case("indistinguishable-partial", "indistinguishable",
          "I need to replace my son's insurance", "dependent", "replace", "primary",
          expected="escalated", catalog="indistinguishable"),
]

# The correction-coverage case starts fully specified, so the engine routes
# before any question; the correction arrives as a follow-up utterance.
FOLLOW_UPS = {"correct-coverage": "Actually it's secondary, not primary"}


def _catalog(name: str):
    return indistinguishable_catalog() if name == "indistinguishable" else default_catalog()


def run_case(case: Case) -> dict:
    session = ClarificationSession(catalog=_catalog(case.catalog))
    session.user_turn(case.utterance)
    optimal = optimal_expected_questions(tuple(session.candidates))
    premature = 0
    if session.status == "routed" and len(session.candidates) != 1:
        premature += 1
    if case.name in FOLLOW_UPS and session.status == "routed":
        # User corrects after routing: engine must re-route, not stay wrong.
        session.user_turn(FOLLOW_UPS[case.name])
    turns = 0
    while session.status in ("asking", "needs_confirmation") and turns < 8:
        dim = session.next_question()
        answer = case.answer_overrides.get(dim) or ANSWER_TEXT[(dim, case.truth[dim])]
        session.user_turn(answer)
        turns += 1
        if session.status == "routed" and len(session.candidates) != 1:
            premature += 1
    outcome = (
        session.routed_workflow.workflow_id if session.routed_workflow else "escalated"
    )
    unsupported = 1 if outcome != "escalated" and outcome != case.expected else 0

    fixed = FixedQuestionnaire(catalog=_catalog(case.catalog))
    fixed.start(case.utterance)
    for dim in FIXED_ORDER:
        answer = case.answer_overrides.get(dim)
        if answer is None or dim not in case.answer_overrides:
            answer = ANSWER_TEXT[(dim, case.truth[dim])]
        fixed.answer(answer)
    fixed_outcome = fixed.routed_workflow.workflow_id if fixed.routed_workflow else "escalated"

    return {
        "name": case.name,
        "category": case.category,
        "expected": case.expected,
        "outcome": outcome,
        "correct": outcome == case.expected,
        "questions": session.questions_asked,
        "unnecessary_questions": session.unnecessary_questions,
        "premature_decisions": premature,
        "unsupported_handoffs": unsupported,
        "optimal_expected_questions": None if math.isinf(optimal) else round(optimal, 3),
        "excess_vs_optimal": None
        if math.isinf(optimal)
        else round(session.questions_asked - optimal, 3),
        "fixed_questions": fixed.questions_asked,
        "fixed_unnecessary_questions": fixed.unnecessary_questions,
        "fixed_outcome": fixed_outcome,
        "fixed_correct": fixed_outcome == case.expected,
    }


def run_benchmark() -> dict:
    rows = [run_case(c) for c in CASES]
    n = len(rows)
    engine_q = sum(r["questions"] for r in rows)
    fixed_q = sum(r["fixed_questions"] for r in rows)
    excess = [r["excess_vs_optimal"] for r in rows if r["excess_vs_optimal"] is not None]
    return {
        "conversations": n,
        "engine": {
            "correct_outcomes": sum(r["correct"] for r in rows),
            "correct_routing_rate": round(sum(r["correct"] for r in rows) / n, 4),
            "total_questions": engine_q,
            "avg_questions": round(engine_q / n, 3),
            "unnecessary_questions": sum(r["unnecessary_questions"] for r in rows),
            "premature_decisions": sum(r["premature_decisions"] for r in rows),
            "unsupported_handoffs": sum(r["unsupported_handoffs"] for r in rows),
            "escalations": sum(1 for r in rows if r["outcome"] == "escalated"),
            "avg_excess_vs_optimal": round(sum(excess) / len(excess), 3) if excess else None,
        },
        "fixed_questionnaire": {
            "correct_outcomes": sum(r["fixed_correct"] for r in rows),
            "total_questions": fixed_q,
            "avg_questions": round(fixed_q / n, 3),
            "unnecessary_questions": sum(r["fixed_unnecessary_questions"] for r in rows),
        },
        "question_reduction_vs_fixed_pct": round(100 * (1 - engine_q / fixed_q), 1),
        "rows": rows,
    }
