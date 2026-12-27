"""FastAPI app: conversation UI with candidate elimination + info gain.

Modes:
- engine: deterministic extraction + clarification engine
- fixed: fixed questionnaire baseline
- live: Gemini-only baseline (LLM asks/routes; engine runs as a shadow so
  you can see whether its route was actually supported). 503 without a key.
- engine-live: Gemini extraction feeding the same deterministic engine.
"""
from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .baselines import FixedQuestionnaire
from .benchmark import run_benchmark
from .engine import ClarificationSession
from .llm import LLMUnavailable, api_key, baseline_decision, extract_with_llm, model_name
from .prompts import load_prompt

app = FastAPI(title="Agent Clarification Engine")
STATIC = Path(__file__).parent / "static"
_sessions: dict[str, dict] = {}


class StartRequest(BaseModel):
    mode: str = "engine"


class MessageRequest(BaseModel):
    session_id: str
    text: str


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "live_key_configured": bool(api_key()), "model": model_name()}


@app.get("/api/prompt")
def prompt() -> dict:
    return {
        "extraction": load_prompt("extraction.md"),
        "baseline": load_prompt("baseline.md"),
    }


@app.get("/api/benchmark")
def benchmark() -> dict:
    return run_benchmark()


@app.post("/api/start")
def start(req: StartRequest) -> dict:
    if req.mode not in ("engine", "fixed", "live", "engine-live"):
        raise HTTPException(400, f"unknown mode {req.mode}")
    if req.mode in ("live", "engine-live") and not api_key():
        raise HTTPException(503, "GEMINI_API_KEY is not set; live mode unavailable")
    sid = uuid.uuid4().hex
    _sessions[sid] = {
        "mode": req.mode,
        "engine": ClarificationSession(),
        "fixed": FixedQuestionnaire(),
        "live_history": [],
        "live_questions": 0,
        "live_route": None,
    }
    return {"session_id": sid, "mode": req.mode, "state": _state(sid)}


def _state(sid: str) -> dict:
    s = _sessions[sid]
    state = s["engine"].snapshot()
    state["mode"] = s["mode"]
    if s["mode"] == "fixed":
        fixed = s["fixed"]
        state["fixed"] = {
            "questions_asked": fixed.questions_asked,
            "unnecessary_questions": fixed.unnecessary_questions,
            "answers": fixed.answers,
            "done": fixed.done,
            "routed_workflow": fixed.routed_workflow.workflow_id
            if fixed.routed_workflow
            else None,
            "history": fixed.history,
        }
    if s["mode"] == "live":
        state["live"] = {
            "questions_asked": s["live_questions"],
            "route": s["live_route"],
            "history": s["live_history"],
            "route_supported": (
                s["live_route"] in state["candidates"]
                and len(state["candidates"]) == 1
            )
            if s["live_route"]
            else None,
        }
    return state


@app.post("/api/message")
def message(req: MessageRequest) -> dict:
    s = _sessions.get(req.session_id)
    if s is None:
        raise HTTPException(404, "unknown session; start a new one")
    mode = s["mode"]
    try:
        if mode == "engine":
            reply = s["engine"].user_turn(req.text)
        elif mode == "engine-live":
            extraction = extract_with_llm(req.text)
            reply = s["engine"].user_turn(req.text, extraction=extraction)
        elif mode == "fixed":
            fixed = s["fixed"]
            # Shadow engine tracks what was actually knowable.
            s["engine"].user_turn(req.text)
            if fixed.done:
                reply = "That questionnaire is complete; start a new conversation."
            elif fixed.questions_asked == 0:
                reply = fixed.start(req.text)
            else:
                reply = fixed.answer(req.text)
        else:  # live Gemini-only baseline, engine as shadow
            s["engine"].user_turn(req.text)
            s["live_history"].append({"role": "user", "text": req.text})
            conversation = "\n".join(
                f"{t['role']}: {t['text']}" for t in s["live_history"]
            )
            decision = baseline_decision(conversation)
            if decision.action == "route" and decision.workflow_id:
                s["live_route"] = decision.workflow_id
                reply = f"Routed to workflow '{decision.workflow_id}'."
            else:
                s["live_questions"] += 1
                reply = decision.question or "Could you clarify?"
            s["live_history"].append({"role": "engine", "text": reply})
    except LLMUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    return {"reply": reply, "state": _state(req.session_id)}
