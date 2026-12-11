"""End-to-end smoke test: the sample KB index, the real RAG subgraph, the compliance tool
and the main workflow in dummy mode (USR-002-01, USR-002-02/AC-4).

This is also the contract test for the state keys the UI, eval and load test read:
``steps``, ``sources``, ``timings`` and ``compliance_result``.
"""

import pytest

from tests.support.helpers import DEMO_QUESTION


@pytest.fixture
def wf(index_env):
    from govassist.api import workflow

    return workflow


def test_demo_question_end_to_end(wf):
    state = wf.run(DEMO_QUESTION)

    assert len(state["subtasks"]) == 3
    assert sorted(state["results"]) == [0, 1, 2]
    for result in state["results"].values():
        assert result["documents"] and result["no_relevant_sources"] is False

    assert state["answer"].strip()
    labels = [s["label"] for s in state["sources"]]
    assert labels and len(labels) == len(set(labels))
    for source in state["sources"]:
        assert set(source) == {"source", "section", "doc_type", "label"}
        assert source["doc_type"] in {"adr", "runbook", "policy"}

    compliance = state["compliance_result"]
    assert compliance["status"] == "fail"
    failed = {r["rule_id"] for r in compliance["results"] if not r["passed"]}
    assert {"DR-01", "AI-03"} <= failed
    assert "DR-01" in state["answer"]

    names = [s["name"] for s in state["steps"]]
    assert "run_compliance_check" in names
    assert not [s for s in state["steps"] if s["status"] == "retry"]
    assert {"retrieval", "decompose", "synthesize_answer", "llm.answer"} <= set(state["timings"])


def test_single_topic_question_end_to_end(wf):
    state = wf.run("Which region may we host customer data in?")
    assert len(state["subtasks"]) == 1
    assert state["attempts"] == {0: 1}
    assert state["compliance_result"] == {}
    assert any(s["source"] == "data-residency-policy.md" for s in state["sources"])
    assert "Could not answer" not in state["answer"]


def test_off_topic_question_retries_once_then_states_the_gap(wf):
    question = "recipe for sourdough bread"
    state = wf.run(question)
    assert state["subtasks"] == [question]
    assert state["attempts"] == {0: 2}
    assert state["sources"] == []
    assert "Could not answer" in state["answer"] and question in state["answer"]
