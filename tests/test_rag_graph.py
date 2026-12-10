"""USR-001-02: standalone RAG subgraph (retrieve -> grade -> bounded rewrite)."""
import sys

import pytest

from govassist import config
from govassist.timing import TimingAccumulator, use_accumulator

OUTPUT_KEYS = {"documents", "rewrites_used", "steps", "no_relevant_sources"}
COVERED = "Which region may we host customer data in?"
VAGUE_BUT_COVERED = "What are the rules?"  # first search misses, one rewrite recovers (dummy mode)
OFF_TOPIC = "recipe for sourdough bread"


def _names(result):
    return [s["name"] for s in result["steps"]]


@pytest.fixture
def rag(index_env):
    from govassist.rag.graph import rag_graph

    return rag_graph


# ---- USR-001-02/AC-1 --------------------------------------------------------------
def test_relevant_question_returns_sourced_graded_chunks(rag):
    result = rag.invoke({"question": COVERED})
    assert set(result) == OUTPUT_KEYS
    assert result["no_relevant_sources"] is False
    assert result["rewrites_used"] == 0
    assert result["documents"]
    for doc in result["documents"]:
        assert doc["text"]
        assert set(doc["metadata"]) >= {"source", "doc_type", "title", "section"}
    assert result["documents"][0]["metadata"]["source"] == "data-residency-policy.md"
    assert _names(result) == ["retrieve", "grade_documents"]
    assert all(set(s) >= {"name", "detail"} for s in result["steps"])


def test_dummy_grader_uses_distance_threshold(rag):
    result = rag.invoke({"question": COVERED})
    assert all(d["distance"] <= config.DUMMY_RELEVANCE_MAX_DISTANCE for d in result["documents"])


def test_ollama_mode_grades_each_chunk_with_the_llm(monkeypatch, rag):
    import govassist.rag.graph as g

    class FakeLLM:
        mode = "ollama"

        def __init__(self):
            self.kinds = []

        def invoke(self, kind, prompt):
            self.kinds.append(kind)
            return "yes, relevant" if "(data-residency-policy.md" in prompt else "no"

    fake = FakeLLM()
    monkeypatch.setattr(g, "get_llm", lambda: fake)
    result = rag.invoke({"question": COVERED})
    assert fake.kinds.count("grade") == 4
    assert 1 <= len(result["documents"]) < 4
    assert result["no_relevant_sources"] is False


# ---- USR-001-02/AC-2 --------------------------------------------------------------
def test_weak_first_result_triggers_one_rewrite_then_succeeds(rag):
    result = rag.invoke({"question": VAGUE_BUT_COVERED})
    assert _names(result) == ["retrieve", "grade_documents", "rewrite_query", "retrieve", "grade_documents"]
    assert result["rewrites_used"] == 1
    assert result["documents"] and result["no_relevant_sources"] is False


def test_irrelevant_question_stops_after_two_rewrites(rag):
    result = rag.invoke({"question": OFF_TOPIC})
    assert _names(result) == ["retrieve", "grade_documents", "rewrite_query"] * 2 + ["retrieve", "grade_documents"]
    assert result["rewrites_used"] == 2
    assert result["no_relevant_sources"] is True
    assert result["documents"] == []
    assert set(result) == OUTPUT_KEYS


def test_loop_is_bounded_even_if_everything_is_graded_irrelevant(monkeypatch, rag):
    import govassist.rag.graph as g

    calls = []

    def always_far(query, k=4, chroma_dir=None):
        calls.append(query)
        return [{"text": "x", "metadata": {"source": "a.md", "doc_type": "adr", "title": "t", "section": "s"}, "distance": 0.99}]

    monkeypatch.setattr(g, "search", always_far)
    result = rag.invoke({"question": "anything"})
    assert len(calls) == 1 + config.MAX_REWRITES == 3
    assert result["rewrites_used"] == 2 and result["no_relevant_sources"] is True


def test_rewritten_query_is_used_for_next_retrieval(monkeypatch, rag):
    import govassist.rag.graph as g

    seen = []
    real = g.search
    monkeypatch.setattr(g, "search", lambda q, k=4, chroma_dir=None: seen.append(q) or real(q, k))
    rag.invoke({"question": VAGUE_BUT_COVERED})
    assert seen[0] == VAGUE_BUT_COVERED and seen[1] != seen[0] and seen[1].startswith(VAGUE_BUT_COVERED)


# ---- USR-001-02/AC-3 --------------------------------------------------------------
def test_standalone_invoke_needs_only_a_question_and_no_workflow_module(rag):
    result = rag.invoke({"question": COVERED})
    assert result["documents"]
    assert "govassist.workflow" not in sys.modules


def test_subgraph_is_compiled_with_its_own_three_nodes(rag):
    nodes = set(rag.get_graph().nodes) - {"__start__", "__end__"}
    assert {"retrieve", "grade_documents", "rewrite_query"} <= nodes


def test_retrieval_is_timed(rag):
    with use_accumulator(TimingAccumulator()) as acc:
        rag.invoke({"question": COVERED})
    assert len(acc.calls()["retrieval"]) == 1


def test_cli_prints_steps_and_sources(index_env, capsys):
    from govassist.rag import graph

    assert graph.main([COVERED]) == 0
    out = capsys.readouterr().out
    assert "retrieve" in out and "data-residency-policy.md" in out
    assert graph.main([OFF_TOPIC]) == 0
    assert "no relevant sources" in capsys.readouterr().out.lower()
