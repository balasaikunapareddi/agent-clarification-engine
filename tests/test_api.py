import os

import pytest
from fastapi.testclient import TestClient

from clarification_engine.app import app
from clarification_engine.prompts import load_prompt

client = TestClient(app)


def test_health_and_prompt_visible():
    health = client.get("/api/health").json()
    assert health["ok"] is True
    assert "gemini" in health["model"]
    prompt = client.get("/api/prompt").json()
    assert "evidence_span" in prompt["extraction"]
    assert load_prompt("extraction.md") == prompt["extraction"]


def test_engine_flow_via_api():
    start = client.post("/api/start", json={"mode": "engine"}).json()
    sid = start["session_id"]
    assert len(start["state"]["candidates"]) == 8
    resp = client.post("/api/message", json={
        "session_id": sid, "text": "I need to replace my son's insurance",
    }).json()
    assert len(resp["state"]["candidates"]) == 2
    assert resp["state"]["next_question"] == "coverage"
    assert resp["state"]["information_gain_bits"]["coverage"] == pytest.approx(1.0)
    resp = client.post("/api/message", json={"session_id": sid, "text": "Primary"}).json()
    assert resp["state"]["status"] == "routed"
    assert resp["state"]["routed_workflow"] == "dependent-replace-primary"
    assert resp["state"]["questions_asked"] == 1


def test_fixed_mode_via_api():
    sid = client.post("/api/start", json={"mode": "fixed"}).json()["session_id"]
    resp = client.post("/api/message", json={
        "session_id": sid, "text": "I need to replace my son's insurance",
    }).json()
    assert resp["state"]["fixed"]["questions_asked"] == 1
    assert resp["state"]["fixed"]["unnecessary_questions"] == 1


def test_benchmark_endpoint():
    bench = client.get("/api/benchmark").json()
    assert bench["conversations"] == 40
    assert bench["engine"]["unsupported_handoffs"] == 0


def test_live_mode_503_without_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert client.post("/api/start", json={"mode": "live"}).status_code == 503
    assert client.post("/api/start", json={"mode": "engine-live"}).status_code == 503


def test_unknown_session_404():
    resp = client.post("/api/message", json={"session_id": "nope", "text": "hi"})
    assert resp.status_code == 404


def test_index_serves_ui():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Clarification Engine" in resp.text
    assert "Information gain" in resp.text
