"""USR-002-01 / USR-002-02/AC-4: the main LangGraph workflow.

The RAG subgraph is replaced by a fake here (fast and deterministic); the real
subgraph over the sample index is exercised by ``test_smoke_e2e.py``.
``govassist.workflow`` is imported lazily so ``test_rag_graph`` can still check that the
subgraph runs without it.
"""
import json

import pytest

from govassist.timing import TimingAccumulator, use_accumulator
from tests.conftest import DEMO_QUESTION

MAIN_NODES = {
    "decompose",
    "extract_compliance_params",
    "research_subtask",
    "check_completeness",
    "run_compliance_check",
    "synthesize_answer",
}
RAG_NODES = {"retrieve", "grade_documents", "rewrite_query"}
STEP_STATUSES = {"done", "retry", "failed", "skipped"}
TWO_TOPIC_QUESTION = "Which ADRs and policies apply to logging?"  # dummy: 2 sub-tasks, no params
SIMPLE_QUESTION = "Which region may we host customer data in?"  # dummy: 1 sub-task, partial params


def _doc(source, section, doc_type="policy"):
    return {
        "text": f"Text of {source} / {section}.",
        "metadata": {"source": source, "doc_type": doc_type, "title": source, "section": section},
        "distance": 0.3,
    }


DOCS = [
    _doc("data-residency-policy.md", "Rule DR-01"),
    _doc("adr-007-self-hosted-models.md", "Decision", "adr"),
]


class FakeRag:
    """Stands in for ``rag_graph``; ``empty(question)`` decides when nothing is found."""

    def __init__(self, empty=lambda question: False):
        self.empty = empty
        self.calls = []

    def invoke(self, inputs):
        assert set(inputs) == {"question"}  # the subgraph contract: input is {question} only
        question = inputs["question"]
        self.calls.append(question)
        if self.empty(question):
            return {"documents": [], "rewrites_used": 2, "no_relevant_sources": True,
                    "steps": [{"name": "retrieve", "detail": "0 relevant"}]}
        return {"documents": list(DOCS), "rewrites_used": 0, "no_relevant_sources": False,
                "steps": [{"name": "retrieve", "detail": "2 relevant"}]}


@pytest.fixture
def wf():
    from govassist import workflow

    return workflow


@pytest.fixture
def fake_rag(monkeypatch, wf):
    fake = FakeRag()
    monkeypatch.setattr(wf, "rag_graph", fake)
    return fake


def _names(state):
    return [s["name"] for s in state["steps"]]


def _steps(state, name):
    return [s for s in state["steps"] if s["name"] == name]


def _dummy_subtasks(question):
    from govassist.llm import DummyLLM

    return json.loads(DummyLLM().invoke("decompose", question))


# ---- graph structure -----------------------------------------------------------------
def test_main_graph_has_the_six_nodes_and_none_of_the_rag_nodes(wf):
    nodes = set(wf.workflow_graph.get_graph().nodes) - {"__start__", "__end__"}
    assert nodes == MAIN_NODES
    assert len(nodes) >= 5
    assert not nodes & RAG_NODES


def test_check_completeness_is_a_conditional_edge(wf):
    edges = [e for e in wf.workflow_graph.get_graph().edges if e.source == "check_completeness"]
    assert edges and all(e.conditional for e in edges)
    assert {e.target for e in edges} == {"research_subtask", "run_compliance_check", "synthesize_answer"}


def test_export_mermaid_renders_every_node(wf):
    diagram = wf.export_mermaid()
    assert isinstance(diagram, str)
    for node in MAIN_NODES:
        assert node in diagram


def test_state_contract_is_documented(wf):
    for key in ("steps", "sources", "timings", "compliance_result"):
        assert key in wf.__doc__


# ---- USR-002-01/AC-1 -----------------------------------------------------------------
def test_demo_question_is_decomposed_researched_and_combined(wf, fake_rag):
    state = wf.run(DEMO_QUESTION)
    assert 2 <= len(state["subtasks"]) <= 4
    assert state["subtasks"] == _dummy_subtasks(DEMO_QUESTION)
    assert sorted(state["results"]) == list(range(len(state["subtasks"])))
    # each sub-task researched independently, once, with its own text
    assert fake_rag.calls == state["subtasks"]
    for i, result in state["results"].items():
        assert result["documents"] and result["no_relevant_sources"] is False
        assert state["attempts"][i] == 1
    assert state["answer"].strip()


def test_sources_are_deduplicated_file_section_entries(wf, fake_rag):
    state = wf.run(DEMO_QUESTION)
    sources = state["sources"]
    # every sub-task returned the same two chunks -> two sources, not six
    assert [s["label"] for s in sources] == [
        "data-residency-policy.md – Rule DR-01",
        "adr-007-self-hosted-models.md – Decision",
    ]
    assert sources[0] == {
        "source": "data-residency-policy.md",
        "section": "Rule DR-01",
        "doc_type": "policy",
        "label": "data-residency-policy.md – Rule DR-01",
    }
    assert sources[1]["doc_type"] == "adr"


# ---- USR-002-01/AC-2 -----------------------------------------------------------------
def test_empty_subtask_is_searched_again_once_and_the_answer_names_the_gap(monkeypatch, wf):
    subtasks = _dummy_subtasks(TWO_TOPIC_QUESTION)
    assert len(subtasks) == 2
    gap = subtasks[1]
    fake = FakeRag(empty=lambda q: gap in q)
    monkeypatch.setattr(wf, "rag_graph", fake)

    state = wf.run(TWO_TOPIC_QUESTION)

    assert state["attempts"] == {0: 1, 1: 2}
    assert [q for q in fake.calls if subtasks[0] in q] == [subtasks[0]]
    gap_calls = [q for q in fake.calls if gap in q]
    assert len(gap_calls) == 2
    assert gap_calls[0] == gap
    assert gap_calls[1] != gap and gap_calls[1].startswith(gap)  # original text + broadened query
    assert state["results"][1]["no_relevant_sources"] is True
    retries = [s for s in state["steps"] if s["status"] == "retry"]
    assert len(retries) == 1 and retries[0]["name"] == "check_completeness"
    assert any(s["status"] == "failed" for s in _steps(state, "check_completeness"))
    assert "Could not answer" in state["answer"]
    assert gap in state["answer"]
    assert subtasks[0] not in state["answer"].split("Could not answer", 1)[1]


def test_retry_that_finds_sources_completes_the_subtask(monkeypatch, wf):
    subtasks = _dummy_subtasks(TWO_TOPIC_QUESTION)
    fake = FakeRag(empty=lambda q: q == subtasks[1])  # only the first, unbroadened search misses
    monkeypatch.setattr(wf, "rag_graph", fake)

    state = wf.run(TWO_TOPIC_QUESTION)

    assert state["attempts"] == {0: 1, 1: 2}
    assert state["results"][1]["no_relevant_sources"] is False
    assert "Could not answer" not in state["answer"]


def test_every_subtask_empty_is_bounded_and_reported(monkeypatch, wf):
    fake = FakeRag(empty=lambda q: True)
    monkeypatch.setattr(wf, "rag_graph", fake)
    state = wf.run(DEMO_QUESTION)
    n = len(state["subtasks"])
    assert len(fake.calls) == 2 * n
    assert all(a == 2 for a in state["attempts"].values())
    assert state["sources"] == []
    for subtask in state["subtasks"]:
        assert subtask in state["answer"]


# ---- USR-002-01/AC-3 -----------------------------------------------------------------
def test_simple_question_stays_one_subtask_without_extra_search(wf, fake_rag):
    state = wf.run(SIMPLE_QUESTION)
    assert state["subtasks"] == [SIMPLE_QUESTION]
    assert fake_rag.calls == [SIMPLE_QUESTION]
    assert len(_steps(state, "research_subtask")) == 1
    assert not [s for s in state["steps"] if s["status"] == "retry"]
    assert state["answer"].strip()


class ScriptedLLM:
    """Dummy LLM with some prompt kinds overridden (a value or an exception)."""

    mode = "dummy"

    def __init__(self, **overrides):
        from govassist.llm import DummyLLM

        self.dummy = DummyLLM()
        self.overrides = overrides

    def invoke(self, kind, prompt):
        if kind in self.overrides:
            value = self.overrides[kind]
            if isinstance(value, Exception):
                raise value
            return value
        return self.dummy.invoke(kind, prompt)


@pytest.mark.parametrize(
    "decompose_output",
    [RuntimeError("LLM unreachable"), "not json at all", "[]", '{"a": 1}', '[1, 2]', '["", "  "]'],
)
def test_decompose_failure_falls_back_to_one_subtask(monkeypatch, wf, fake_rag, decompose_output):
    monkeypatch.setattr(wf, "get_llm", lambda: ScriptedLLM(decompose=decompose_output))
    state = wf.run(DEMO_QUESTION)
    assert state["subtasks"] == [DEMO_QUESTION]
    assert fake_rag.calls == [DEMO_QUESTION]
    assert state["answer"].strip()


def test_decompose_accepts_json_inside_prose_and_caps_at_four(monkeypatch, wf, fake_rag):
    six = json.dumps([f"topic {i}" for i in range(6)])
    monkeypatch.setattr(wf, "get_llm", lambda: ScriptedLLM(decompose=f"Sure! Here you go:\n{six}\n"))
    state = wf.run("anything")
    assert state["subtasks"] == ["topic 0", "topic 1", "topic 2", "topic 3"]


def test_decompose_failure_is_recorded_without_crashing(monkeypatch, wf, fake_rag):
    monkeypatch.setattr(wf, "get_llm", lambda: ScriptedLLM(decompose=RuntimeError("LLM unreachable")))
    state = wf.run(SIMPLE_QUESTION)
    assert "LLM unreachable" in (state["error"] or "")
    assert _steps(state, "decompose")[0]["status"] == "done"


# ---- USR-002-02/AC-4 -----------------------------------------------------------------
def test_demo_question_runs_the_compliance_tool_and_cites_its_rules(wf, fake_rag):
    state = wf.run(DEMO_QUESTION)
    assert state["compliance_params"] == {
        "data_type": "customer_pii",
        "hosting_region": "us-east",
        "model_type": "third_party_api",
    }
    result = state["compliance_result"]
    assert result["status"] == "fail"
    failed = {r["rule_id"] for r in result["results"] if not r["passed"]}
    assert {"DR-01", "AI-03"} <= failed
    step = _steps(state, "run_compliance_check")
    assert len(step) == 1 and step[0]["status"] == "done"
    assert "FAIL" in step[0]["detail"] and "DR-01" in step[0]["detail"] and "AI-03" in step[0]["detail"]
    assert "data-residency-policy.md" in step[0]["detail"]
    for rule_id in failed:
        assert rule_id in state["answer"]


def test_compliance_tool_is_called_through_its_tool_interface(monkeypatch, wf, fake_rag):
    from govassist.compliance.tool import check_compliance

    calls = []

    class Spy:
        def invoke(self, params):
            calls.append(params)
            return check_compliance.invoke(params)

    monkeypatch.setattr(wf, "check_compliance", Spy())
    wf.run(DEMO_QUESTION)
    assert calls == [{"data_type": "customer_pii", "hosting_region": "us-east", "model_type": "third_party_api"}]


@pytest.mark.parametrize("question", [TWO_TOPIC_QUESTION, SIMPLE_QUESTION])
def test_compliance_is_skipped_without_all_three_parameters(wf, fake_rag, question):
    state = wf.run(question)
    assert state["compliance_params"] == {}
    assert state["compliance_result"] == {}
    assert "run_compliance_check" not in _names(state)
    extract = _steps(state, "extract_compliance_params")
    assert len(extract) == 1 and extract[0]["status"] == "skipped"


@pytest.mark.parametrize(
    "params_output",
    [
        RuntimeError("LLM unreachable"),
        "no json",
        '{"data_type": "customer_pii", "hosting_region": "mars-north", "model_type": "self_hosted"}',
        '{"data_type": "customer_pii", "hosting_region": null, "model_type": "self_hosted"}',
    ],
)
def test_undeterminable_or_invalid_parameters_skip_compliance(monkeypatch, wf, fake_rag, params_output):
    monkeypatch.setattr(wf, "get_llm", lambda: ScriptedLLM(extract_params=params_output))
    state = wf.run(DEMO_QUESTION)
    assert state["compliance_params"] == {}
    assert state["compliance_result"] == {}
    assert "run_compliance_check" not in _names(state)


def test_parameters_from_the_llm_are_normalised(monkeypatch, wf, fake_rag):
    raw = 'Result: {"data_type": " Public ", "hosting_region": "EU-West", "model_type": "self_hosted"}'
    monkeypatch.setattr(wf, "get_llm", lambda: ScriptedLLM(extract_params=raw))
    state = wf.run(DEMO_QUESTION)
    assert state["compliance_params"] == {"data_type": "public", "hosting_region": "eu-west", "model_type": "self_hosted"}
    assert state["compliance_result"]["status"] == "pass"


# ---- steps / timings / stream contract -----------------------------------------------
def test_step_records_have_the_documented_shape_and_order(wf, fake_rag):
    state = wf.run(DEMO_QUESTION)
    for step in state["steps"]:
        assert set(step) == {"name", "detail", "status", "duration"}
        assert step["status"] in STEP_STATUSES
        assert isinstance(step["duration"], float) and step["duration"] >= 0
        assert step["detail"]
    first_seen = list(dict.fromkeys(_names(state)))
    assert first_seen == [
        "decompose",
        "extract_compliance_params",
        "research_subtask",
        "check_completeness",
        "run_compliance_check",
        "synthesize_answer",
    ]
    assert len(_steps(state, "research_subtask")) == len(state["subtasks"])


def test_timings_cover_nodes_and_llm_calls_per_run(wf, fake_rag):
    with use_accumulator(TimingAccumulator()) as outer:
        state = wf.run(DEMO_QUESTION)
    timings = state["timings"]
    for stage in MAIN_NODES | {"llm.decompose", "llm.extract_params", "llm.answer"}:
        assert stage in timings and timings[stage] >= 0
    assert outer.totals() == {}  # each run has its own accumulator
    again = wf.run(DEMO_QUESTION)["timings"]
    assert set(again) == set(timings)


def test_run_returns_every_contract_key(wf, fake_rag):
    state = wf.run(SIMPLE_QUESTION)
    for key in ("question", "subtasks", "results", "attempts", "current", "compliance_params",
                "compliance_result", "answer", "sources", "steps", "timings", "error"):
        assert key in state
    assert state["question"] == SIMPLE_QUESTION
    assert state["error"] is None


def test_stream_yields_one_update_event_per_node_run(wf, fake_rag):
    events = list(wf.stream(DEMO_QUESTION))
    assert all(isinstance(e, dict) and len(e) == 1 for e in events)
    nodes = [next(iter(e)) for e in events]
    assert nodes[0] == "decompose" and nodes[-1] == "synthesize_answer"
    assert set(nodes) == MAIN_NODES
    streamed_steps = [s for e in events for s in (next(iter(e.values())) or {}).get("steps", [])]
    assert [s["name"] for s in streamed_steps] == _names(wf.run(DEMO_QUESTION))
    final = events[-1]["synthesize_answer"]
    assert final["answer"].strip() and final["timings"]
