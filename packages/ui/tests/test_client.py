"""govassist.ui.client: the frontend's view of the API (decoding, errors, unreachable backend)."""

from __future__ import annotations

import json

import httpx
import pytest

from govassist.ui import client


def _serve(monkeypatch, handler):
    monkeypatch.setattr(
        client, "get_client", lambda: httpx.Client(base_url="http://api.test", transport=httpx.MockTransport(handler))
    )


def _ndjson(*events) -> httpx.Response:
    return httpx.Response(
        200, text="".join(json.dumps(e) + "\n" for e in events), headers={"content-type": "application/x-ndjson"}
    )


def test_stream_restores_the_int_subtask_indices(monkeypatch):
    result = {"subtask": "q", "documents": [], "rewrites_used": 0, "no_relevant_sources": True}
    _serve(
        monkeypatch,
        lambda request: _ndjson(
            {"type": "update", "node": "research_subtask", "data": {"results": {"1": result}, "attempts": {"1": 2}}},
            {"type": "end"},
        ),
    )
    (event,) = list(client.stream("q"))
    assert event == {"research_subtask": {"results": {1: result}, "attempts": {1: 2}}}


def test_stream_error_line_raises_with_the_failed_node(monkeypatch):
    _serve(
        monkeypatch,
        lambda request: _ndjson(
            {"type": "update", "node": "decompose", "data": {"subtasks": ["q"]}},
            {"type": "error", "message": "RuntimeError: boom", "failed_node": "extract_compliance_params"},
        ),
    )
    events = client.stream("q")
    assert next(events) == {"decompose": {"subtasks": ["q"]}}
    with pytest.raises(client.ApiStreamError, match="RuntimeError: boom") as info:
        next(events)
    assert info.value.failed_node == "extract_compliance_params"


def test_stream_cut_short_raises(monkeypatch):
    _serve(monkeypatch, lambda request: _ndjson({"type": "update", "node": "decompose", "data": {}}))
    with pytest.raises(client.ApiError, match="ended the stream"):
        list(client.stream("q"))


def test_stream_http_error_raises(monkeypatch):
    _serve(monkeypatch, lambda request: httpx.Response(422, json={"detail": "question missing"}))
    with pytest.raises(client.ApiError, match="HTTP 422"):
        list(client.stream(""))


def test_unreachable_api(monkeypatch):
    def refused(request):
        raise httpx.ConnectError("connection refused", request=request)

    _serve(monkeypatch, refused)
    assert client.llm_status() is None
    with pytest.raises(client.ApiError, match="cannot reach the API"):
        list(client.stream("q"))


def test_api_url_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv("GOVASSIST_API_URL", raising=False)
    assert client.api_url() == "http://localhost:8000"
    monkeypatch.setenv("GOVASSIST_API_URL", "http://api:8000/")
    assert client.api_url() == "http://api:8000"
