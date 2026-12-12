"""HTTP API (govassist.api.server): health, LLM status, /ask and the NDJSON /ask/stream."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from govassist.api import server, workflow
from tests.support.helpers import DEMO_QUESTION, collect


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


def test_llm_reports_the_available_model(client):
    response = client.get("/llm")

    assert response.status_code == 200
    assert response.json() == {"available": True, "model": "llama3.2:3b"}


def test_llm_reports_503_with_the_reason_when_ollama_is_not_ready(client, monkeypatch):
    from govassist.api import llm
    from govassist.api.llm import factory

    def unavailable(model, base_url):
        raise llm.LLMUnavailableError("Ollama is unreachable at http://localhost:11434 (refused).")

    monkeypatch.setattr(factory, "connect", unavailable)

    response = client.get("/llm")

    assert response.status_code == 503
    assert response.json() == {
        "available": False,
        "model": "llama3.2:3b",
        "error": "Ollama is unreachable at http://localhost:11434 (refused).",
    }


def test_stream_sends_every_workflow_update_then_end(client):
    events = _events(client, DEMO_QUESTION)
    expected = [node for event in collect(workflow.stream(DEMO_QUESTION)) for node in event]

    assert events[-1] == {"type": "end"}
    updates = events[:-1]
    assert all(e["type"] == "update" for e in updates)
    assert [e["node"] for e in updates if e["node"] != "research_subtask"] == [
        n
        for n in expected
        if n != "research_subtask"  # parallel branches may finish in any order
    ]
    assert sorted(e["node"] for e in updates) == sorted(expected)

    final = {key: value for e in updates for key, value in e["data"].items()}  # the last value of each key
    assert final["answer"] == workflow.run(DEMO_QUESTION)["answer"]
    assert final["compliance_result"]["status"] == "fail"
    assert final["sources"] and all("label" in s for s in final["sources"])


def test_stream_subtask_indices_arrive_as_string_keys(client):
    research = [e for e in _events(client, DEMO_QUESTION) if e.get("node") == "research_subtask"]
    assert research
    for e in research:
        assert all(key.isdigit() for key in e["data"]["results"])


def test_stream_error_is_the_last_line_and_names_the_failed_node(client, monkeypatch):
    async def failing(question):
        yield {"decompose": {"subtasks": ["a"], "steps": [{"name": "decompose", "detail": "", "status": "done"}]}}
        raise workflow.NodeFailedError("extract_compliance_params", RuntimeError("Ollama went away"))

    monkeypatch.setattr(workflow, "stream", failing)
    events = _events(client, "anything")
    assert [e["type"] for e in events] == ["update", "error"]
    assert events[-1]["message"] == "RuntimeError: Ollama went away"
    assert events[-1]["failed_node"] == "extract_compliance_params"


def test_a_failure_outside_any_node_is_reported_as_the_workflow(client, monkeypatch):
    async def failing(question):
        raise RuntimeError("recursion limit")
        yield  # an async generator, as workflow.stream is

    monkeypatch.setattr(workflow, "stream", failing)
    (event,) = _events(client, "anything")
    assert event == {"type": "error", "message": "RuntimeError: recursion limit", "failed_node": "workflow"}


def test_a_real_node_failure_names_that_node(client, monkeypatch):
    from tests.support.dummy_llm import DummyLLM

    class FailingAnswerLLM(DummyLLM):
        def _complete(self, prompt_kind, prompt):
            if prompt_kind == "answer":
                raise ConnectionError("Ollama went away")
            return super()._complete(prompt_kind, prompt)

    monkeypatch.setattr(workflow.nodes, "get_llm", FailingAnswerLLM)
    event = _events(client, DEMO_QUESTION)[-1]
    assert event["message"] == "ConnectionError: Ollama went away"
    assert event["failed_node"] == "synthesize_answer"


def test_ask_returns_the_final_state(client):
    body = client.post("/ask", json={"question": DEMO_QUESTION}).json()
    assert body["answer"] and body["sources"]
    assert body["compliance_result"]["status"] == "fail"
    assert [s["name"] for s in body["steps"]][0] == "decompose"


def test_ask_answers_503_with_the_reason_while_ollama_is_not_ready(client, monkeypatch):
    from govassist.api import llm

    def unavailable():
        raise llm.LLMUnavailableError("Ollama is unreachable at http://localhost:11434 (refused).")

    monkeypatch.setattr(workflow.nodes, "get_llm", unavailable)

    response = client.post("/ask", json={"question": DEMO_QUESTION})

    assert response.status_code == 503
    assert response.json() == {"detail": "Ollama is unreachable at http://localhost:11434 (refused)."}


def test_ask_answers_503_without_an_index(monkeypatch, tmp_path):
    monkeypatch.setenv("GOVASSIST_CHROMA_DIR", str(tmp_path / "nothing"))
    with TestClient(server.app) as c:
        response = c.post("/ask", json={"question": DEMO_QUESTION})
    assert response.status_code == 503
    assert "python -m govassist.ingest" in response.json()["detail"]


@pytest.mark.parametrize("payload", [{}, {"question": ""}])
def test_ask_rejects_a_missing_question(client, payload):
    assert client.post("/ask", json=payload).status_code == 422
    assert client.post("/ask/stream", json=payload).status_code == 422
