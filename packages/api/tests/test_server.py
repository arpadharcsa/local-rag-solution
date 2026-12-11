"""HTTP API (govassist.api.server): health, LLM status, /ask and the NDJSON /ask/stream."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from govassist.api import server, workflow
from tests.helpers import DEMO_QUESTION


@pytest.fixture
def client(index_env):
    with TestClient(server.app) as c:  # runs the lifespan (warm-up) like uvicorn does
        yield c


def _events(client: TestClient, question: str) -> list[dict]:
    with client.stream("POST", "/ask/stream", json={"question": question}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/x-ndjson")
        return [json.loads(line) for line in response.iter_lines() if line]


def test_health_is_ok_with_an_index(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "index": True}


def test_health_is_503_without_an_index(monkeypatch, tmp_path):
    monkeypatch.setenv("GOVASSIST_CHROMA_DIR", str(tmp_path / "nothing"))
    with TestClient(server.app) as c:
        response = c.get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "no_index"


def test_llm_reports_the_dummy_mode(client):
    body = client.get("/llm").json()
    assert body["mode"] == "dummy" and body["provider"] == "dummy"
    assert body["model"]


def test_stream_sends_every_workflow_update_then_end(client):
    events = _events(client, DEMO_QUESTION)
    expected = [node for event in workflow.stream(DEMO_QUESTION) for node in event]

    assert events[-1] == {"type": "end"}
    updates = events[:-1]
    assert all(e["type"] == "update" for e in updates)
    assert [e["node"] for e in updates if e["node"] != "research_subtask"] == [
        n for n in expected if n != "research_subtask"  # parallel branches may finish in any order
    ]
    assert sorted(e["node"] for e in updates) == sorted(expected)

    final: dict = {}
    for e in updates:
        server.merge_update(final, e["data"])
    assert final["answer"] == workflow.run(DEMO_QUESTION)["answer"]
    assert final["compliance_result"]["status"] == "fail"
    assert final["sources"] and all("label" in s for s in final["sources"])


def test_stream_keeps_the_run_timings(client):
    # The timing accumulator is a context variable: the run must stay in one thread.
    events = _events(client, DEMO_QUESTION)
    last = [e for e in events if e["type"] == "update"][-1]["data"]
    assert last["timings"].get("retrieval", 0) > 0
    assert last["call_counts"].get("retrieval", 0) >= 1


def test_stream_subtask_indices_arrive_as_string_keys(client):
    research = [e for e in _events(client, DEMO_QUESTION) if e.get("node") == "research_subtask"]
    assert research
    for e in research:
        assert all(key.isdigit() for key in e["data"]["results"])
        assert set(e["data"]["attempts"]) == set(e["data"]["results"])


def test_stream_error_is_the_last_line_and_names_the_running_node(client, monkeypatch):
    def failing(question):
        yield {"decompose": {"subtasks": ["a"], "steps": [{"name": "decompose", "detail": "", "status": "done"}]}}
        raise RuntimeError("Ollama went away")

    monkeypatch.setattr(workflow, "stream", failing)
    events = _events(client, "anything")
    assert [e["type"] for e in events] == ["update", "error"]
    assert events[-1]["message"] == "RuntimeError: Ollama went away"
    assert events[-1]["failed_node"] == "extract_compliance_params"


def test_running_node_follows_the_completeness_route():
    assert server.running_node(None, {}) == "decompose"
    assert server.running_node("synthesize_answer", {}) == "verify_answer"
    # every sub-task answered, no compliance parameters -> straight to the answer
    state = {"subtasks": ["a"], "results": {0: {"no_relevant_sources": False}}, "attempts": {0: 1},
             "compliance_params": {}}
    assert server.running_node("check_completeness", state) == "synthesize_answer"


def test_ask_returns_the_final_state(client):
    body = client.post("/ask", json={"question": DEMO_QUESTION}).json()
    assert body["answer"] and body["sources"]
    assert body["compliance_result"]["status"] == "fail"
    assert [s["name"] for s in body["steps"]][0] == "decompose"


@pytest.mark.parametrize("payload", [{}, {"question": ""}])
def test_ask_rejects_a_missing_question(client, payload):
    assert client.post("/ask", json=payload).status_code == 422
    assert client.post("/ask/stream", json=payload).status_code == 422
