"""Standalone RAG subgraph (retrieve -> grade -> bounded rewrite)."""

import json
import subprocess
import sys

import pytest

from govassist.api.rag import search_tool
from govassist.core import config
from govassist.core.timing import TimingAccumulator, use_accumulator
from tests.support.dummy_llm import DUMMY_RELEVANCE_MAX_DISTANCE, DummyLLM
from tests.support.helpers import ROOT

OUTPUT_KEYS = {"documents", "rewrites_used", "steps", "no_relevant_sources"}
COVERED = "Which region may we host customer data in?"
VAGUE_BUT_COVERED = "What are the rules?"
OFF_TOPIC = "recipe for sourdough bread"


def _names(result):
    return [s["name"] for s in result["steps"]]


def _verdict(yes):
    """The raw ``grade`` answer: the JSON string ``"yes"`` or ``"no"``."""
    return json.dumps("yes" if yes else "no")


def _verdicts(*verdicts):
    """The raw ``grade_batch`` answer: a JSON list."""
    return json.dumps(list(verdicts))


def _batch_chunks(prompt):
    """The numbered chunk paragraphs of a ``grade_batch`` prompt, in order."""
    return [part for part in prompt.split("\n\n") if part.startswith("Chunk ")]


class KeywordGrader(DummyLLM):
    """Grades a chunk relevant only when its prompt contains ``keyword`` (never, without one)."""

    def __init__(self, keyword=None):
        self.keyword = keyword

    def _relevant(self, text):
        return bool(self.keyword and self.keyword in text)

    def _complete(self, prompt_kind, prompt):
        if prompt_kind == "grade":
            return _verdict(self._relevant(prompt))
        if prompt_kind == "grade_batch":
            return _verdicts(*("yes" if self._relevant(chunk) else "no" for chunk in _batch_chunks(prompt)))
        return super()._complete(prompt_kind, prompt)


@pytest.fixture
def grade_by_keyword(monkeypatch):
    """The LLM grades every chunk (no distance gate) with a :class:`KeywordGrader`."""
    import govassist.api.rag.graph as g

    monkeypatch.setenv("GOVASSIST_GRADE_MAX_DISTANCE", "off")

    def use(keyword=None):
        monkeypatch.setattr(g, "get_llm", lambda: KeywordGrader(keyword))

    use()
    return use


@pytest.fixture
def rag(index_env):
    from govassist.api.rag.graph import rag_graph

    return rag_graph


# ---- a covered question -------------------------------------------------------------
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


def test_grading_keeps_only_chunks_within_the_distance_gate(rag):
    result = rag.invoke({"question": COVERED})
    assert all(d["distance"] <= float(DUMMY_RELEVANCE_MAX_DISTANCE) for d in result["documents"])


def test_the_llm_grades_each_chunk_near_the_question(monkeypatch, rag):
    import govassist.api.rag.graph as g

    fake = FakeLLM(
        grade_batch=lambda p: _verdicts(
            *("yes" if "(data-residency-policy.md" in chunk else "no" for chunk in _batch_chunks(p))
        )
    )
    monkeypatch.setattr(g, "get_llm", lambda: fake)
    result = rag.invoke({"question": COVERED})
    assert fake.calls == ["grade_batch"]  # one call for the 4 chunks near the question
    assert 1 <= len(result["documents"]) < 4
    assert result["no_relevant_sources"] is False


# ---- the bounded rewrite loop -------------------------------------------------------
def test_weak_first_result_triggers_one_rewrite_then_succeeds(monkeypatch, rag, grade_by_keyword):
    # Controlled search: the question's own search returns an off-topic chunk, the rewritten
    # query a relevant one. (On the sample index the dummy LLM cannot show this: the first
    # search already returns the chunks nearest to the question, so a rewrite only helps with
    # a real LLM grader. It used to "recover" only by grading against the rewritten query.)
    def search(query, k=4, where=None):
        text = (
            "Sourdough bread needs flour, water and salt."
            if query == COVERED
            else "Customer PII is hosted only in EU regions: eu-west or eu-central."
        )
        return [
            {
                "text": text,
                "metadata": {"source": "x.md", "doc_type": "policy", "title": "t", "section": "s"},
                "distance": 0.99,
            }
        ]

    monkeypatch.setattr(search_tool, "search", search)
    grade_by_keyword("EU regions")
    result = rag.invoke({"question": COVERED})
    assert _names(result) == ["retrieve", "grade_documents", "rewrite_query", "retrieve", "grade_documents"]
    assert result["rewrites_used"] == 1
    assert result["documents"] and result["no_relevant_sources"] is False
    assert "EU regions" in result["documents"][0]["text"]


def test_irrelevant_question_stops_after_two_rewrites(rag, grade_by_keyword):
    result = rag.invoke({"question": OFF_TOPIC})
    assert _names(result) == ["retrieve", "grade_documents", "rewrite_query"] * 2 + ["retrieve", "grade_documents"]
    assert result["rewrites_used"] == 2
    assert result["no_relevant_sources"] is True
    assert result["documents"] == []
    assert set(result) == OUTPUT_KEYS


def test_loop_is_bounded_even_if_everything_is_graded_irrelevant(monkeypatch, rag, grade_by_keyword):
    calls = []

    def always_far(query, k=4, where=None):
        calls.append(query)
        meta = {"source": "a.md", "doc_type": "adr", "title": "t", "section": "s"}
        return [{"text": "x", "metadata": meta, "distance": 0.99}]

    monkeypatch.setattr(search_tool, "search", always_far)
    result = rag.invoke({"question": "anything"})
    assert len(calls) == 1 + config.get_settings().max_rewrites == 3
    assert result["rewrites_used"] == 2 and result["no_relevant_sources"] is True


def test_rewritten_query_is_used_for_next_retrieval(monkeypatch, rag, grade_by_keyword):
    seen = []
    real = search_tool.search
    monkeypatch.setattr(search_tool, "search", lambda q, k=4, where=None: seen.append(q) or real(q, k))
    rag.invoke({"question": VAGUE_BUT_COVERED})
    assert seen[0] == VAGUE_BUT_COVERED and seen[1] != seen[0] and seen[1].startswith(VAGUE_BUT_COVERED)


# ---- runs on its own ----------------------------------------------------------------
def test_standalone_invoke_needs_only_a_question_and_no_workflow_module(rag):
    result = rag.invoke({"question": COVERED})
    assert result["documents"]
    # checked in a fresh interpreter: other test modules may have imported the workflow already
    code = "import sys; import govassist.api.rag.graph; sys.exit('govassist.api.workflow' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT, timeout=120).returncode == 0


def test_subgraph_is_compiled_with_its_own_three_nodes(rag):
    nodes = set(rag.get_graph().nodes) - {"__start__", "__end__"}
    assert {"retrieve", "grade_documents", "rewrite_query"} <= nodes


def test_retrieval_is_timed(rag):
    with use_accumulator(TimingAccumulator()) as acc:
        rag.invoke({"question": COVERED})
    assert len(acc.calls()["retrieval"]) == 1


def test_the_search_tool_is_a_langchain_tool_that_can_search_one_document(index_env):
    tool = search_tool.search_tool
    assert tool.name == "search_knowledge_base" and set(tool.args) == {"query", "k", "source"}

    hits = tool.invoke({"query": COVERED, "k": 2, "source": "ai-governance-policy.md"})

    assert len(hits) == 2 and {hit["metadata"]["source"] for hit in hits} == {"ai-governance-policy.md"}


def test_cli_prints_steps_and_sources(index_env, capsys):
    from govassist.api.rag import graph

    assert graph.main([COVERED]) == 0
    out = capsys.readouterr().out
    assert "retrieve" in out and "data-residency-policy.md" in out
    assert graph.main([OFF_TOPIC]) == 0
    assert "no relevant sources" in capsys.readouterr().out.lower()


# ---- grading uses the question, not a drifted search query (eval finding Q19) --------
GENERIC_QUERY = "governance policies, architecture decisions and runbooks"


def test_an_off_topic_question_stays_unanswered_under_a_generic_search_query(rag):
    import govassist.api.rag.graph as g

    # the generic query alone retrieves close governance chunks...
    assert rag.invoke({"question": GENERIC_QUERY})["no_relevant_sources"] is False
    # ...but they are not relevant to the question actually asked (a rewrite that drifted)
    question = "Who won the 2022 FIFA World Cup?"
    state = {"question": question, "query": f"{question} ({GENERIC_QUERY})"}
    retrieved = g.retrieve(state)
    assert retrieved["documents"]
    assert g.grade_documents({**state, **retrieved})["graded"] == []


def test_grading_measures_the_distance_to_the_question(monkeypatch, rag):
    import govassist.api.rag.graph as g
    from govassist.api.rag import grading

    seen = []
    real_embed = grading.embed
    monkeypatch.setattr(grading, "embed", lambda texts: seen.append(texts) or real_embed(texts))
    rag.invoke({"question": COVERED})
    assert seen == []  # search query == question: Chroma's distances are reused, nothing re-embedded
    rewritten = {"question": COVERED, "query": f"{COVERED} policy"}  # the state after a rewrite
    g.grade_documents({**rewritten, **g.retrieve(rewritten)})
    assert seen and seen[0][0] == COVERED  # otherwise the chunks are measured against the question


# ---- batch grading (load-test optimisation): one LLM call grades all chunks -----------
class FakeLLM(DummyLLM):
    """LLM stand-in: ``answers[kind]`` is a function of the prompt that returns the raw answer."""

    model = "fake"

    def __init__(self, **answers):
        self.answers = answers
        self.calls = []

    def _complete(self, kind, prompt):
        self.calls.append(kind)
        return self.answers[kind](prompt)


def _graded_with(monkeypatch, rag, fake):
    import govassist.api.rag.graph as g

    monkeypatch.setattr(g, "get_llm", lambda: fake)
    return rag.invoke({"question": COVERED})


def test_batch_mode_grades_every_chunk_in_one_call(monkeypatch, rag):
    fake = FakeLLM(grade_batch=lambda p: _verdicts("yes", "no", "yes", "no"))
    result = _graded_with(monkeypatch, rag, fake)
    assert fake.calls == ["grade_batch"]
    assert len(result["documents"]) == 2
    assert result["steps"][1]["detail"] == "2/4 chunks relevant (1 batch call)"


def test_an_unusable_batch_answer_falls_back_to_one_call_per_chunk(monkeypatch, rag):
    fake = FakeLLM(grade_batch=lambda p: _verdicts("yes", "no"), grade=lambda p: _verdict(True))  # 2 for 4 chunks
    result = _graded_with(monkeypatch, rag, fake)
    assert fake.calls == ["grade_batch"] + ["grade"] * 4
    assert len(result["documents"]) == 4
    assert "1 call per chunk" in result["steps"][1]["detail"]


def test_batch_prompt_numbers_the_chunks_and_names_their_source(monkeypatch, rag):
    prompts = []
    fake = FakeLLM(grade_batch=lambda p: prompts.append(p) or _verdicts(*["yes"] * 4))
    _graded_with(monkeypatch, rag, fake)
    assert prompts[0].startswith(f"Question: {COVERED}")
    assert "Chunk 1 (data-residency-policy.md - " in prompts[0] and "Chunk 4 (" in prompts[0]
    assert prompts[0].endswith("Reply with a JSON list of exactly 4 verdicts, one per chunk 1-4.")


def test_max_rewrites_switch_bounds_the_loop(monkeypatch, rag):
    monkeypatch.setenv("GOVASSIST_MAX_REWRITES", "0")
    result = rag.invoke({"question": OFF_TOPIC})
    assert _names(result) == ["retrieve", "grade_documents"] and result["rewrites_used"] == 0


# ---- distance gate before LLM grading ---------------------------------------------------
OFF_TOPIC = "Who won the 2022 FIFA World Cup?"


def test_chunks_far_from_the_question_are_rejected_without_an_llm_call(monkeypatch, rag):
    monkeypatch.delenv("GOVASSIST_GRADE_MAX_DISTANCE")  # the production default
    fake = FakeLLM(
        grade_batch=lambda p: _verdicts(*["yes"] * p.count("\nChunk ")),
        grade=lambda p: _verdict(True),
        rewrite=lambda p: "football world cup winner 2022",
    )
    import govassist.api.rag.graph as g

    monkeypatch.setattr(g, "get_llm", lambda: fake)
    result = rag.invoke({"question": OFF_TOPIC})
    assert result["no_relevant_sources"] is True and result["documents"] == []
    assert fake.calls == []  # no grading call, and no rewrite: rewording cannot add the topic
    assert result["rewrites_used"] == 0
    (grade,) = [s["detail"] for s in result["steps"] if s["name"] == "grade_documents"]
    assert "all over the distance cap 0.75, no LLM call" in grade and grade.endswith("no rewrite")


def test_only_the_near_chunks_go_to_the_llm(monkeypatch, rag):
    from govassist.core.store import search

    distances = [d["distance"] for d in search(COVERED)]
    cap = sorted(distances)[1] + 1e-6  # exactly two chunks within the cap
    monkeypatch.setenv("GOVASSIST_GRADE_MAX_DISTANCE", str(cap))
    prompts = []
    fake = FakeLLM(grade_batch=lambda p: prompts.append(p) or _verdicts("yes", "yes"))
    result = _graded_with(monkeypatch, rag, fake)
    assert fake.calls == ["grade_batch"]
    assert prompts[0].count("\n\nChunk ") == 2
    assert len(result["documents"]) == 2 and all(d["distance"] <= cap for d in result["documents"])
    n, far = len(distances), len(distances) - 2
    assert result["steps"][1]["detail"] == f"2/{n} chunks relevant (1 batch call; {far} over the distance cap)"


def test_gate_off_sends_every_chunk_to_the_llm(monkeypatch, rag):
    monkeypatch.setenv("GOVASSIST_GRADE_MAX_DISTANCE", "off")
    fake = FakeLLM(grade_batch=lambda p: _verdicts(*["no"] * 4), rewrite=lambda p: "x")
    import govassist.api.rag.graph as g

    monkeypatch.setattr(g, "get_llm", lambda: fake)
    rag.invoke({"question": OFF_TOPIC})
    assert "grade_batch" in fake.calls


def test_near_but_rejected_chunks_still_get_rewrites(monkeypatch, rag):
    fake = FakeLLM(
        grade_batch=lambda p: _verdicts(*["no"] * p.count("\n\nChunk ")),
        grade=lambda p: _verdict(False),
        rewrite=lambda p: "data residency regions",
    )
    result = _graded_with(monkeypatch, rag, fake)
    assert fake.calls.count("rewrite") == result["rewrites_used"] == 2
