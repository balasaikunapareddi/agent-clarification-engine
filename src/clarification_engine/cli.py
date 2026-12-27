"""CLI: run-all (benchmark + worked examples), live-check, serve."""
from __future__ import annotations

import argparse
import json
import math
import sys

from .baselines import FixedQuestionnaire
from .benchmark import run_benchmark
from .catalog import default_catalog, indistinguishable_catalog
from .engine import (
    ClarificationSession,
    entropy,
    information_gain,
    optimal_expected_questions,
    optimal_worst_case_questions,
)
from .llm import LLMUnavailable, api_key, baseline_decision, extract_with_llm, model_name

HEADLINE = "I need to replace my son's insurance"


def _headline() -> dict:
    session = ClarificationSession()
    reply = session.user_turn(HEADLINE)
    before = len(session.catalog)
    after = len(session.candidates)
    fixed = FixedQuestionnaire()
    fixed.start(HEADLINE)
    for answer in ("For my son", "Replace", "Primary"):
        fixed.answer(answer)
    session.user_turn("Primary")
    return {
        "utterance": HEADLINE,
        "candidates_before": before,
        "candidates_after_utterance": after,
        "eliminated": before - after,
        "engine_first_reply": reply,
        "engine_questions_total": session.questions_asked,
        "engine_routed": session.routed_workflow.workflow_id
        if session.routed_workflow
        else None,
        "fixed_questions_total": fixed.questions_asked,
        "fixed_unnecessary_questions": fixed.unnecessary_questions,
    }


def _info_gain_examples() -> list[dict]:
    catalog = default_catalog()
    examples = []
    for label, cands in [
        ("8 candidates, subject splits 4/4", catalog),
        ("2 candidates differing only in coverage",
         [w for w in catalog if w.workflow_id in
          ("dependent-replace-primary", "dependent-replace-secondary")]),
        ("8 candidates, subject splits 6/2 (uneven split gains less)",
         [type(catalog[0])(f"synthetic-{i}", {"subject": "self" if i < 6 else "dependent",
                                              "action": "add", "coverage": "primary"})
          for i in range(8)]),
        ("4 candidates all primary (coverage already implied)",
         [w for w in catalog if w.values["coverage"] == "primary"]),
    ]:
        dim = "coverage" if "coverage" in label else "subject"
        groups: dict[str, int] = {}
        for wf in cands:
            groups[wf.values[dim]] = groups.get(wf.values[dim], 0) + 1
        examples.append({
            "example": label,
            "dimension": dim,
            "split": groups,
            "entropy_bits": round(entropy(len(cands)), 3),
            "information_gain_bits": round(information_gain(cands, dim), 3),
        })
    return examples


def run_all() -> int:
    headline = _headline()
    print("== Headline scenario ==")
    print(json.dumps(headline, indent=2))
    print("\n== Information-gain examples ==")
    for ex in _info_gain_examples():
        print(json.dumps(ex))
    catalog = tuple(default_catalog())
    dup = tuple(indistinguishable_catalog())
    print("\n== Optimal decision tree (DP reference) ==")
    print(f"8 workflows: expected {optimal_expected_questions(catalog):.2f} questions, "
          f"worst case {optimal_worst_case_questions(catalog):.0f}")
    print(f"2 candidates: expected "
          f"{optimal_expected_questions(catalog[:2]):.2f} questions")
    print("indistinguishable catalog: expected "
          f"{optimal_expected_questions(dup)} (inf = escalate, never guess)")
    bench = run_benchmark()
    print("\n== Benchmark: 40 scripted conversations ==")
    summary = {k: v for k, v in bench.items() if k != "rows"}
    print(json.dumps(summary, indent=2))
    by_category: dict[str, list[dict]] = {}
    for row in bench["rows"]:
        by_category.setdefault(row["category"], []).append(row)
    for category, rows in by_category.items():
        print(f"  {category}: {sum(r['correct'] for r in rows)}/{len(rows)} correct, "
              f"avg questions {sum(r['questions'] for r in rows) / len(rows):.2f}")
    ok = (
        bench["engine"]["unsupported_handoffs"] == 0
        and bench["question_reduction_vs_fixed_pct"] >= 30
        and headline["engine_questions_total"] == 1
        and headline["fixed_questions_total"] == 3
    )
    print("\nACCEPTANCE:", "PASS" if ok else "FAIL",
          "(0 unsupported handoffs, >=30% fewer questions than fixed, "
          "headline 1 question vs 3)")
    return 0 if ok else 1


def live_check() -> int:
    if not api_key():
        print("LIVE CHECK NOT RUN: GEMINI_API_KEY is not set in this environment. "
              "No stub was substituted.")
        return 2
    print(f"model: {model_name()}")
    extraction = extract_with_llm(HEADLINE)
    print("extraction:", extraction.model_dump_json())
    session = ClarificationSession()
    reply = session.user_turn(HEADLINE, extraction=extraction)
    print(f"candidates remaining: {len(session.candidates)} "
          f"{[w.workflow_id for w in session.candidates]}")
    print("engine reply:", reply)
    decision = baseline_decision(f"user: {HEADLINE}")
    print("gemini-only baseline:", decision.model_dump_json())
    if decision.action == "route":
        supported = len(session.candidates) == 1
        print(f"baseline routed while {len(session.candidates)} workflows were "
              f"still consistent -> supported: {supported}")
    ok = len(session.candidates) == 2 and session.next_question() == "coverage"
    print("LIVE CHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="clarification-engine")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run-all", help="headline scenario, info gain, optimal tree, benchmark")
    sub.add_parser("live-check", help="live Gemini extraction + baseline on the headline")
    serve = sub.add_parser("serve", help="serve the UI")
    serve.add_argument("--port", type=int, default=8078)
    serve.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args(argv)
    if args.command == "run-all":
        return run_all()
    if args.command == "live-check":
        try:
            return live_check()
        except LLMUnavailable as exc:
            print(f"LIVE CHECK FAILED: {exc}")
            return 1
    import uvicorn

    uvicorn.run("clarification_engine.app:app", host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
