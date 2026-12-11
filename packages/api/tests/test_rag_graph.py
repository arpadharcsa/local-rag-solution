"""USR-001-02: standalone RAG subgraph (retrieve -> grade -> bounded rewrite)."""

import subprocess
import sys

import pytest

from govassist.core import config
from govassist.core.timing import TimingAccumulator, use_accumulator
from tests.dummy_llm import DUMMY_RELEVANCE_MAX_DISTANCE, DummyLLM
from tests.helpers import ROOT

OUTPUT_KEYS = {"documents", "rewrites_used", "steps", "no_relevant_sources"}
COVERED = "Which region may we host customer data in?"
VAGUE_BUT_COVERED = "What are the rules?"
OFF_TOPIC = "recipe for sourdough bread"


def _names(result):
    return [s["name"] for s in result["steps"]]


class KeywordGrader(DummyLLM):
    """Grades a chunk relevant only when its prompt contains ``keyword`` (never, without one)."""

    def __init__(self, keyword=None):
        self.keyword = keyword

    def _complete(self, prompt_kind, prompt):
        if prompt_kind == "grade":
            return "yes" if self.keyword and self.keyword in prompt else "no"
        return super()._complete(prompt_kind, prompt)


@pytest.fixture
def grade_by_keyword(monkeypatch):
    """The LLM grades every chunk, one call each (no distance gate), with a :class:`KeywordGrader`."""
    import govassist.api.rag.graph as g

    monkeypatch.setenv("GRADE_MAX_DISTANCE", "off")
    monkeypatch.setenv("GRADE_MODE", "per_chunk")

    def use(keyword=None):
        monkeypatch.setattr(g, "get_llm", lambda: KeywordGrader(keyword))

    use()
    return use


@pytest.fixture
def rag(index_env):
    from govassist.api.rag.graph import rag_graph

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


def test_grading_keeps_only_chunks_within_the_distance_gate(rag):
    result = rag.invoke({"question": COVERED})
    assert all(d["distance"] <= float(DUMMY_RELEVANCE_MAX_DISTANCE) for d in result["documents"])


def test_the_llm_grades_each_chunk_near_the_question(monkeypatch, rag):
    import govassist.api.rag.graph as g

    class FakeLLM:
        model = "fake"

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
def test_weak_first_result_triggers_one_rewrite_then_succeeds(monkeypatch, rag, grade_by_keyword):
    # Controlled search: the question's own search returns an off-topic chunk, the rewritten
    # query a relevant one. (On the sample index the dummy LLM cannot show this: the first
    # search already returns the chunks nearest to the question, so a rewrite only helps with
    # a real LLM grader. It used to "recover" only by grading against the rewritten query.)
    import govassist.api.rag.graph as g

    def search(query, k=4, chroma_dir=None):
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

    monkeypatch.setattr(g, "search", search)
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
    import govassist.api.rag.graph as g

    calls = []

    def always_far(query, k=4, chroma_dir=None):
        calls.append(query)
        meta = {"source": "a.md", "doc_type": "adr", "title": "t", "section": "s"}
        return [{"text": "x", "metadata": meta, "distance": 0.99}]

    monkeypatch.setattr(g, "search", always_far)
    result = rag.invoke({"question": "anything"})
    assert len(calls) == 1 + config.MAX_REWRITES == 3
    assert result["rewrites_used"] == 2 and result["no_relevant_sources"] is True


def test_rewritten_query_is_used_for_next_retrieval(monkeypatch, rag, grade_by_keyword):
    import govassist.api.rag.graph as g

    seen = []
    real = g.search
    monkeypatch.setattr(g, "search", lambda q, k=4, chroma_dir=None: seen.append(q) or real(q, k))
    rag.invoke({"question": VAGUE_BUT_COVERED})
    assert seen[0] == VAGUE_BUT_COVERED and seen[1] != seen[0] and seen[1].startswith(VAGUE_BUT_COVERED)


# ---- USR-001-02/AC-3 --------------------------------------------------------------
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
    # the generic query alone retrieves close governance chunks...
    assert rag.invoke({"question": GENERIC_QUERY})["no_relevant_sources"] is False
    # ...but they are not relevant to the question actually asked
    result = rag.invoke(
        {"question": "Who won the 2022 FIFA World Cup?", "query": f"Who won the 2022 FIFA World Cup? ({GENERIC_QUERY})"}
    )
    assert result["no_relevant_sources"] is True and result["documents"] == []
    assert result["steps"][0]["detail"].startswith("query='Who won the 2022 FIFA World Cup? (")


def test_grading_measures_the_distance_to_the_question(monkeypatch, rag):
    import govassist.api.rag.graph as g

    seen = []
    real_embed = g.embed
    monkeypatch.setattr(g, "embed", lambda texts: seen.append(texts) or real_embed(texts))
    rag.invoke({"question": COVERED})
    assert seen == []  # search query == question: Chroma's distances are reused, nothing re-embedded
    rag.invoke({"question": COVERED, "query": f"{COVERED} policy"})
    assert seen and seen[0][0] == COVERED  # otherwise the chunks are measured against the question


# ---- batch grading (load-test optimisation): one LLM call grades all chunks -----------
class FakeLLM:
    """LLM stand-in: ``answers[kind]`` is a function of the prompt."""

    model = "fake"

    def __init__(self, **answers):
        self.answers = answers
        self.calls = []

    def invoke(self, kind, prompt):
        self.calls.append(kind)
        return self.answers[kind](prompt)


def _graded_with(monkeypatch, rag, fake):
    import govassist.api.rag.graph as g

    monkeypatch.setattr(g, "get_llm", lambda: fake)
    return rag.invoke({"question": COVERED})


def test_batch_mode_grades_every_chunk_in_one_call(monkeypatch, rag):
    fake = FakeLLM(grade_batch=lambda p: 'Here you go: ["yes", "no", "yes", "no"]')
    result = _graded_with(monkeypatch, rag, fake)
    assert fake.calls == ["grade_batch"]
    assert len(result["documents"]) == 2
    assert result["steps"][1]["detail"] == "2/4 chunks relevant (1 batch call)"


def test_an_unusable_batch_answer_falls_back_to_one_call_per_chunk(monkeypatch, rag):
    fake = FakeLLM(grade_batch=lambda p: '["yes", "no"]', grade=lambda p: "yes")  # 2 verdicts for 4 chunks
    result = _graded_with(monkeypatch, rag, fake)
    assert fake.calls == ["grade_batch"] + ["grade"] * 4
    assert len(result["documents"]) == 4
    assert "1 call per chunk" in result["steps"][1]["detail"]


def test_per_chunk_mode_is_the_old_behaviour(monkeypatch, rag):
    monkeypatch.setenv("GRADE_MODE", "per_chunk")
    fake = FakeLLM(grade=lambda p: "no" if "Chunk (adr-012" in p else "yes")
    result = _graded_with(monkeypatch, rag, fake)
    assert fake.calls == ["grade"] * 4
    assert all(d["metadata"]["source"] != "adr-012-eu-hosting-default.md" for d in result["documents"])


def test_batch_prompt_numbers_the_chunks_and_names_their_source(monkeypatch, rag):
    prompts = []
    fake = FakeLLM(grade_batch=lambda p: prompts.append(p) or '["yes", "yes", "yes", "yes"]')
    _graded_with(monkeypatch, rag, fake)
    assert prompts[0].startswith(f"Question: {COVERED}")
    assert "Chunk 1 (data-residency-policy.md - " in prompts[0] and "Chunk 4 (" in prompts[0]
    assert prompts[0].endswith("Reply with a JSON list of exactly 4 verdicts, one per chunk 1-4.")


@pytest.mark.parametrize(
    "raw, expected",
    [
        ('["yes", "No", "YES"]', [True, False, True]),
        ("[true, false, true]", [True, False, True]),
        ('Sure! ["no","no","yes"] hope it helps', [False, False, True]),
        ('["yes", "no"]', None),  # wrong length
        ('["yes", "maybe", "no"]', None),
        ("yes, no, yes", None),
    ],
)
def test_parse_verdicts(raw, expected):
    from govassist.api.rag.graph import _parse_verdicts

    assert _parse_verdicts(raw, 3) == expected


def test_max_rewrites_switch_bounds_the_loop(monkeypatch, rag):
    monkeypatch.setenv("MAX_REWRITES", "0")
    result = rag.invoke({"question": OFF_TOPIC})
    assert _names(result) == ["retrieve", "grade_documents"] and result["rewrites_used"] == 0


# ---- distance gate before LLM grading ---------------------------------------------------
OFF_TOPIC = "Who won the 2022 FIFA World Cup?"


def test_chunks_far_from_the_question_are_rejected_without_an_llm_call(monkeypatch, rag):
    monkeypatch.delenv("GRADE_MAX_DISTANCE")  # the production default
    fake = FakeLLM(
        grade_batch=lambda p: "[" + ", ".join(['"yes"'] * p.count("\nChunk ")) + "]",
        grade=lambda p: "yes",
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
    monkeypatch.setenv("GRADE_MAX_DISTANCE", str(cap))
    prompts = []
    fake = FakeLLM(grade_batch=lambda p: prompts.append(p) or '["yes", "yes"]')
    result = _graded_with(monkeypatch, rag, fake)
    assert fake.calls == ["grade_batch"]
    assert prompts[0].count("\n\nChunk ") == 2
    assert len(result["documents"]) == 2 and all(d["distance"] <= cap for d in result["documents"])
    n, far = len(distances), len(distances) - 2
    assert result["steps"][1]["detail"] == f"2/{n} chunks relevant (1 batch call; {far} over the distance cap)"


@pytest.mark.parametrize(
    "raw, expected",
    [
        (None, 0.75),
        ("0.5", 0.5),
        ("off", None),
        ("0", None),
        ("0.0", None),
    ],
)
def test_grade_max_distance_setting(monkeypatch, raw, expected):
    from govassist.core import config

    if raw is None:
        monkeypatch.delenv("GRADE_MAX_DISTANCE", raising=False)
    else:
        monkeypatch.setenv("GRADE_MAX_DISTANCE", raw)
    assert config.llm_grade_max_distance() == expected


def test_gate_off_sends_every_chunk_to_the_llm(monkeypatch, rag):
    monkeypatch.setenv("GRADE_MAX_DISTANCE", "off")
    fake = FakeLLM(grade_batch=lambda p: '["no", "no", "no", "no"]', rewrite=lambda p: "x")
    import govassist.api.rag.graph as g

    monkeypatch.setattr(g, "get_llm", lambda: fake)
    rag.invoke({"question": OFF_TOPIC})
    assert "grade_batch" in fake.calls


def test_near_but_rejected_chunks_still_get_rewrites(monkeypatch, rag):
    fake = FakeLLM(
        grade_batch=lambda p: "[" + ", ".join(['"no"'] * p.count("\n\nChunk ")) + "]",
        grade=lambda p: "no",
        rewrite=lambda p: "data residency regions",
    )
    result = _graded_with(monkeypatch, rag, fake)
    assert fake.calls.count("rewrite") == result["rewrites_used"] == 2
