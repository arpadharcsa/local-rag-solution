"""USR-002-01 / USR-002-02/AC-4: the main LangGraph workflow.

The RAG subgraph is replaced by a fake here (fast and deterministic); the real
subgraph over the sample index is exercised by ``tests/e2e/test_smoke.py``.
``govassist.api.workflow`` is imported lazily so ``test_rag_graph`` can still check that the
subgraph runs without it.
"""

import json
import threading
import time
from collections import Counter

import pytest

from govassist.api.workflow.parsing import Subtasks
from govassist.core.timing import TimingAccumulator, use_accumulator
from tests.support.dummy_llm import DummyLLM
from tests.support.helpers import DEMO_QUESTION

MAIN_NODES = {
    "decompose",
    "extract_compliance_params",
    "research_subtask",
    "check_completeness",
    "run_compliance_check",
    "collect_rule_evidence",
    "synthesize_answer",
    "verify_answer",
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
        self.calls = []  # the search query of every call
        self.questions = []  # what each call grades relevance against

    def invoke(self, inputs):
        assert "question" in inputs and set(inputs) <= {"question", "query"}  # the subgraph input contract
        question = inputs.get("query") or inputs["question"]
        self.calls.append(question)
        self.questions.append(inputs["question"])
        if self.empty(question):
            return {
                "documents": [],
                "rewrites_used": 2,
                "no_relevant_sources": True,
                "steps": [{"name": "retrieve", "detail": "0 relevant"}],
            }
        return {
            "documents": list(DOCS),
            "rewrites_used": 0,
            "no_relevant_sources": False,
            "steps": [{"name": "retrieve", "detail": "2 relevant"}],
        }


@pytest.fixture
def wf():
    from govassist.api import workflow

    return workflow


def _fake_evidence_search(query, k=4, chroma_dir=None, where=None):
    source = where["source"]
    return [{**_doc(source, f"Evidence of {source}"), "text": f"Policy text of {source}: {query[:40]}"}]


@pytest.fixture(autouse=True)
def fake_evidence(monkeypatch, wf):
    """The rule-evidence search, without an index (the real one is covered by tests/e2e/test_smoke.py)."""
    calls = []

    def search(*args, **kwargs):
        calls.append(kwargs.get("where"))
        return _fake_evidence_search(*args, **kwargs)

    monkeypatch.setattr(wf.nodes, "search", search)
    return calls


@pytest.fixture
def fake_rag(monkeypatch, wf):
    fake = FakeRag()
    monkeypatch.setattr(wf.nodes, "rag_graph", fake)
    return fake


def _names(state):
    return [s["name"] for s in state["steps"]]


def _steps(state, name):
    return [s for s in state["steps"] if s["name"] == name]


def _dummy_subtasks(question):
    return DummyLLM().invoke_structured("decompose", question, Subtasks).root


# ---- graph structure -----------------------------------------------------------------
def test_main_graph_has_its_eight_nodes_and_none_of_the_rag_nodes(wf):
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
    # each sub-task researched independently (in parallel, so in any order), once, with its own text
    assert sorted(fake_rag.calls) == sorted(state["subtasks"])
    for i, result in state["results"].items():
        assert result["documents"] and result["no_relevant_sources"] is False
        assert state["attempts"][i] == 1
    assert state["answer"].strip()


def test_sources_are_deduplicated_file_section_entries(wf, fake_rag):
    state = wf.run(DEMO_QUESTION)
    sources = state["sources"]
    # every sub-task returned the same two chunks -> two sources, not six; they come first,
    # then one entry per document behind the compliance rules (the rule evidence)
    assert [s["label"] for s in sources][:2] == [
        "data-residency-policy.md – Rule DR-01",
        "adr-007-self-hosted-models.md – Decision",
    ]
    evidence = [s["label"] for s in sources][2:]
    assert evidence and all(label.split(" – ")[1].startswith("Evidence of") for label in evidence)
    assert len(set(evidence)) == len(evidence)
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
    monkeypatch.setattr(wf.nodes, "rag_graph", fake)

    state = wf.run(TWO_TOPIC_QUESTION)

    assert state["attempts"] == {0: 1, 1: 2}
    assert [q for q in fake.calls if subtasks[0] in q] == [subtasks[0]]
    gap_calls = [q for q in fake.calls if gap in q]
    assert len(gap_calls) == 2
    assert gap_calls[0] == gap
    assert gap_calls[1] != gap and gap_calls[1].startswith(gap)  # original text + broadened query
    # the broadened text is only the search query: relevance is graded against the sub-task itself
    assert sorted(fake.questions[:2]) == sorted([subtasks[0], gap]) and fake.questions[2] == gap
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
    monkeypatch.setattr(wf.nodes, "rag_graph", fake)

    state = wf.run(TWO_TOPIC_QUESTION)

    assert state["attempts"] == {0: 1, 1: 2}
    assert state["results"][1]["no_relevant_sources"] is False
    assert "Could not answer" not in state["answer"]


def test_every_subtask_empty_is_bounded_and_reported(monkeypatch, wf):
    fake = FakeRag(empty=lambda q: True)
    monkeypatch.setattr(wf.nodes, "rag_graph", fake)
    state = wf.run(DEMO_QUESTION)
    n = len(state["subtasks"])
    assert len(fake.calls) == 2 * n
    assert all(a == 2 for a in state["attempts"].values())
    # research found nothing: the only sources are the documents behind the compliance verdict
    assert {s["source"] for s in state["sources"]} == {r["source"] for r in state["compliance_result"]["results"]}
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


class ScriptedLLM(DummyLLM):
    """Dummy LLM with some prompt kinds overridden (a raw answer or an exception)."""

    def __init__(self, **overrides):
        self.overrides = overrides

    def _complete(self, kind, prompt):
        if kind in self.overrides:
            value = self.overrides[kind]
            if isinstance(value, Exception):
                raise value
            return value
        return super()._complete(kind, prompt)


@pytest.mark.parametrize(
    "decompose_output",
    [
        RuntimeError("LLM unreachable"),
        "not json at all",
        "[]",
        '{"a": 1}',
        "[1, 2]",
        '["", "  "]',
    ],
)
def test_decompose_failure_falls_back_to_one_subtask(monkeypatch, wf, fake_rag, decompose_output):
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: ScriptedLLM(decompose=decompose_output))
    state = wf.run(DEMO_QUESTION)
    assert state["subtasks"] == [DEMO_QUESTION]
    assert fake_rag.calls == [DEMO_QUESTION]
    assert state["answer"].strip()


def test_decompose_caps_the_subtasks_at_four(monkeypatch, wf, fake_rag):
    six = json.dumps([f"topic {i}" for i in range(6)])
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: ScriptedLLM(decompose=six))
    state = wf.run("anything")
    assert state["subtasks"] == ["topic 0", "topic 1", "topic 2", "topic 3"]


def test_decompose_failure_is_recorded_without_crashing(monkeypatch, wf, fake_rag):
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: ScriptedLLM(decompose=RuntimeError("LLM unreachable")))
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
    from govassist.api.compliance.tool import check_compliance

    calls = []

    class Spy:
        def invoke(self, params):
            calls.append(params)
            return check_compliance.invoke(params)

    monkeypatch.setattr(wf.nodes, "check_compliance", Spy())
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
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: ScriptedLLM(extract_params=params_output))
    state = wf.run(DEMO_QUESTION)
    assert state["compliance_params"] == {}
    assert state["compliance_result"] == {}
    assert "run_compliance_check" not in _names(state)


def test_valid_parameters_from_the_llm_are_used(monkeypatch, wf, fake_rag):
    raw = '{"data_type": "public", "hosting_region": "eu-west", "model_type": "self_hosted"}'
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: ScriptedLLM(extract_params=raw))
    state = wf.run(DEMO_QUESTION)
    expected = {"data_type": "public", "hosting_region": "eu-west", "model_type": "self_hosted"}
    assert state["compliance_params"] == expected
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
        "collect_rule_evidence",
        "synthesize_answer",
        "verify_answer",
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
    for key in (
        "question",
        "subtasks",
        "results",
        "attempts",
        "compliance_params",
        "compliance_result",
        "answer",
        "sources",
        "steps",
        "timings",
        "call_counts",
        "error",
    ):
        assert key in state
    assert state["question"] == SIMPLE_QUESTION
    assert state["error"] is None


def test_stream_yields_one_update_event_per_node_run(wf, fake_rag):
    events = list(wf.stream(DEMO_QUESTION))
    assert all(isinstance(e, dict) and len(e) == 1 for e in events)
    nodes = [next(iter(e)) for e in events]
    assert nodes[0] == "decompose" and nodes[-2:] == ["synthesize_answer", "verify_answer"]
    assert set(nodes) == MAIN_NODES
    streamed_steps = [s for e in events for s in (next(iter(e.values())) or {}).get("steps", [])]
    # parallel branches report as they finish, so compare as multisets; the phases keep their order
    assert Counter((s["name"], s["detail"]) for s in streamed_steps) == Counter(
        (s["name"], s["detail"]) for s in wf.run(DEMO_QUESTION)["steps"]
    )
    assert list(dict.fromkeys(s["name"] for s in streamed_steps)) == list(dict.fromkeys(_names(wf.run(DEMO_QUESTION))))
    final = events[-2]["synthesize_answer"]
    assert final["answer"].strip() and final["timings"]
    assert events[-1]["verify_answer"]["verification"]["faithful"] is True


def test_call_counts_count_llm_calls_and_searches_per_run(wf, fake_rag):
    state = wf.run(DEMO_QUESTION)
    counts = state["call_counts"]
    assert counts["llm.decompose"] == 1 and counts["llm.extract_params"] == 1 and counts["llm.answer"] == 1
    assert set(counts) == set(state["timings"])  # one count per timed stage
    assert counts["research_subtask"] == len(fake_rag.calls)


# ---- parallel research (LangGraph Send map-reduce) ---------------------------------
class SlowRag(FakeRag):
    """Every search takes ``delay`` seconds; records how many ran at the same time."""

    def __init__(self, delay, **kwargs):
        super().__init__(**kwargs)
        self.delay, self.running, self.peak = delay, 0, 0
        self.lock = threading.Lock()

    def invoke(self, inputs):
        with self.lock:
            self.running += 1
            self.peak = max(self.peak, self.running)
        time.sleep(self.delay)
        with self.lock:
            self.running -= 1
        return super().invoke(inputs)


def test_subtasks_are_researched_in_parallel(monkeypatch, wf):
    slow = SlowRag(0.5)
    monkeypatch.setattr(wf.nodes, "rag_graph", slow)
    start = time.perf_counter()
    state = wf.run(DEMO_QUESTION)
    elapsed = time.perf_counter() - start
    n = len(state["subtasks"])
    assert n >= 2 and slow.peak == n  # every sub-task searched at the same time
    assert elapsed < 0.5 * n  # sequential research would take n x 0.5 s
    assert sorted(state["results"]) == list(range(n))


def test_extra_searches_run_in_one_parallel_round(monkeypatch, wf):
    slow = SlowRag(0.3, empty=lambda q: True)
    monkeypatch.setattr(wf.nodes, "rag_graph", slow)
    state = wf.run(DEMO_QUESTION)
    n = len(state["subtasks"])
    assert len(slow.calls) == 2 * n and slow.peak == n
    assert _names(state).count("check_completeness") == 2 * n  # one step per sub-task per round
    assert [s["status"] for s in _steps(state, "check_completeness")] == ["retry"] * n + ["failed"] * n


def test_parallel_branches_keep_per_run_timings(monkeypatch, wf):
    monkeypatch.setattr(wf.nodes, "rag_graph", SlowRag(0.2))
    state = wf.run(DEMO_QUESTION)
    n = len(state["subtasks"])
    assert state["call_counts"]["research_subtask"] == n
    assert state["timings"]["research_subtask"] >= 0.2 * n  # branch times add up across branches


# ---- rule evidence: the compliance tool's output drives a targeted retrieval -------
def test_rule_evidence_searches_each_document_behind_the_evaluated_rules(wf, fake_rag, fake_evidence):
    state = wf.run(DEMO_QUESTION)
    rule_sources = {r["source"] for r in state["compliance_result"]["results"]}
    assert {w["source"] for w in fake_evidence} == rule_sources and len(fake_evidence) == len(rule_sources)
    assert {d["metadata"]["source"] for d in state["rule_evidence"]} == rule_sources
    for doc in state["rule_evidence"]:
        rules = [r for r in state["compliance_result"]["results"] if r["source"] == doc["metadata"]["source"]]
        assert doc["rule_ids"] == [r["rule_id"] for r in rules]
    cited = {s["source"] for s in state["sources"]}
    assert rule_sources <= cited  # the answer cites every document its verdict rests on
    for source in rule_sources:
        assert f"Policy text of {source}" in state["answer"]
    step = _steps(state, "collect_rule_evidence")[0]
    assert step["status"] == "done" and f"{len(rule_sources)} document(s)" in step["detail"]


def test_rule_evidence_query_is_built_from_the_rules_explanations(monkeypatch, wf, fake_rag):
    queries = []

    def search(q, k=4, chroma_dir=None, where=None):
        queries.append((where["source"], q))
        return []

    monkeypatch.setattr(wf.nodes, "search", search)
    state = wf.run(DEMO_QUESTION)
    for source, query in queries:
        for rule in state["compliance_result"]["results"]:
            if rule["source"] == source:
                assert rule["explanation"] in query


def test_no_compliance_check_means_no_rule_evidence(wf, fake_rag, fake_evidence):
    state = wf.run(TWO_TOPIC_QUESTION)  # no compliance parameters
    assert fake_evidence == [] and state["rule_evidence"] == []
    assert "collect_rule_evidence" not in _names(state)


def test_invalid_parameters_skip_the_rule_evidence(monkeypatch, wf, fake_rag, fake_evidence):
    monkeypatch.setattr(
        wf.nodes,
        "check_compliance",
        type(
            "T",
            (),
            {
                "invoke": staticmethod(
                    lambda p: {"error": "invalid_parameter", "parameter": "x", "allowed_values": [], "message": "bad"}
                )
            },
        )(),
    )
    state = wf.run(DEMO_QUESTION)
    assert fake_evidence == []
    assert _steps(state, "collect_rule_evidence")[0]["status"] == "skipped"


# ---- ablation switches (benchmarks/eval/ablation.py) -----------------------------------
def test_decompose_off_keeps_the_question_whole_without_an_llm_call(monkeypatch, wf, fake_rag):
    monkeypatch.setenv("GOVASSIST_DECOMPOSE", "off")
    state = wf.run(DEMO_QUESTION)
    assert state["subtasks"] == [DEMO_QUESTION] and fake_rag.calls == [DEMO_QUESTION]
    assert "llm.decompose" not in state["call_counts"]


def test_extra_search_off_reports_an_empty_subtask_after_one_search(monkeypatch, wf):
    monkeypatch.setenv("GOVASSIST_EXTRA_SEARCH", "off")
    fake = FakeRag(empty=lambda q: True)
    monkeypatch.setattr(wf.nodes, "rag_graph", fake)
    state = wf.run(DEMO_QUESTION)
    assert len(fake.calls) == len(state["subtasks"])
    assert {s["status"] for s in _steps(state, "check_completeness")} == {"failed"}


def test_rule_evidence_off_skips_the_evidence_search(monkeypatch, wf, fake_rag, fake_evidence):
    monkeypatch.setenv("GOVASSIST_RULE_EVIDENCE", "0")
    state = wf.run(DEMO_QUESTION)
    assert fake_evidence == [] and state["rule_evidence"] == []
    assert _steps(state, "collect_rule_evidence")[0]["status"] == "skipped"
    assert state["compliance_result"]["status"] == "fail"  # the verdict itself does not depend on it


# ---- verify_answer: the grounding check ----------------------------------------------
YES = '"yes"'  # the raw judge answer: a JSON string
NO = '"no"'


class RecordingLLM(ScriptedLLM):
    """ScriptedLLM that records every (kind, prompt); a list override answers call by call."""

    def __init__(self, **overrides):
        super().__init__(**overrides)
        self.prompts = []

    def _complete(self, kind, prompt):
        self.prompts.append((kind, prompt))
        value = self.overrides.get(kind)
        if isinstance(value, list):
            return value.pop(0) if len(value) > 1 else value[0]
        return super()._complete(kind, prompt)

    def kinds(self, kind):
        return [p for k, p in self.prompts if k == kind]


def test_a_supported_answer_is_verified_once_and_returned_unchanged(monkeypatch, wf, fake_rag):
    monkeypatch.setenv("GOVASSIST_VERIFY_JUDGE", "on")
    llm = RecordingLLM()
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: llm)
    state = wf.run(DEMO_QUESTION)
    assert len(llm.kinds("answer")) == 1 and len(llm.kinds("judge")) == 1
    assert state["verification"]["faithful"] is True and state["verification"]["judge"] == "yes"
    assert wf.UNVERIFIED_NOTE not in state["answer"]
    step = _steps(state, "verify_answer")[0]
    assert step["status"] == "done" and "judge: yes" in step["detail"]
    judge = llm.kinds("judge")[0]
    assert judge.startswith(f"Question: {DEMO_QUESTION}") and "\nAnswer: " in judge


def test_an_unsupported_answer_is_rewritten_once_with_the_feedback(monkeypatch, wf, fake_rag):
    monkeypatch.setenv("GOVASSIST_VERIFY_JUDGE", "on")
    llm = RecordingLLM(judge=[NO, YES])
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: llm)
    state = wf.run(DEMO_QUESTION)
    answers = llm.kinds("answer")
    assert len(answers) == 2
    assert "A previous draft was rejected" not in answers[0]
    assert "A previous draft was rejected: the judge found statements" in answers[1]
    assert [s["status"] for s in _steps(state, "verify_answer")] == ["retry", "done"]
    assert "rewritten after verification" in _steps(state, "synthesize_answer")[-1]["detail"]
    assert state["answer_attempts"] == 2 and state["verification"]["faithful"] is True
    assert wf.UNVERIFIED_NOTE not in state["answer"]


def test_an_answer_still_unsupported_after_the_rewrite_is_flagged_not_looped(monkeypatch, wf, fake_rag):
    monkeypatch.setenv("GOVASSIST_VERIFY_JUDGE", "on")
    llm = RecordingLLM(judge=NO)
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: llm)
    state = wf.run(DEMO_QUESTION)
    assert len(llm.kinds("answer")) == wf.MAX_ANSWER_DRAFTS == 2
    assert [s["status"] for s in _steps(state, "verify_answer")] == ["retry", "failed"]
    assert state["answer"].endswith(wf.UNVERIFIED_NOTE)
    assert state["verification"]["faithful"] is False and state["error"] is None


def test_a_citation_of_a_file_no_search_returned_fails_verification(monkeypatch, wf, fake_rag):
    llm = RecordingLLM(answer="Per invented-policy.md, anything goes.", judge=YES)
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: llm)
    state = wf.run(SIMPLE_QUESTION)
    assert state["verification"]["unsupported_citations"] == ["invented-policy.md"]
    assert "cites invented-policy.md, which no search returned" in llm.kinds("answer")[1]
    assert state["answer"].endswith(wf.UNVERIFIED_NOTE)


def test_a_failing_judge_falls_back_to_the_citation_check(monkeypatch, wf, fake_rag):
    monkeypatch.setenv("GOVASSIST_VERIFY_JUDGE", "on")
    llm = RecordingLLM(judge=RuntimeError("judge down"))
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: llm)
    state = wf.run(SIMPLE_QUESTION)
    assert state["verification"]["judge"] == "error" and state["verification"]["faithful"] is True
    assert len(llm.kinds("answer")) == 1


def test_nothing_retrieved_needs_no_judge_and_no_answer_call(monkeypatch, wf):
    monkeypatch.setenv("GOVASSIST_VERIFY_JUDGE", "on")
    monkeypatch.setattr(wf.nodes, "rag_graph", FakeRag(empty=lambda q: True))
    llm = RecordingLLM(answer="Argentina won it (2022_FIFA_World_Cup_Final.txt).")
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: llm)
    state = wf.run("Who won the 2022 FIFA World Cup?")
    assert llm.kinds("judge") == [] and llm.kinds("answer") == []  # a fixed abstention, nothing to invent
    assert state["verification"]["judge"] == "not needed" and state["verification"]["faithful"] is True
    assert state["answer"].startswith(wf.NO_SOURCES_ANSWER) and "Could not answer: " in state["answer"]
    assert state["sources"] == []
    assert "no LLM call" in _steps(state, "synthesize_answer")[0]["detail"]


def test_the_llm_judge_is_off_by_default(monkeypatch, wf, fake_rag):
    monkeypatch.delenv("GOVASSIST_VERIFY_JUDGE", raising=False)
    llm = RecordingLLM(judge=NO)
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: llm)
    state = wf.run(DEMO_QUESTION)
    assert llm.kinds("judge") == [] and len(llm.kinds("answer")) == 1
    assert state["verification"]["judge"] == "off" and state["verification"]["faithful"] is True


def test_verify_answer_off_skips_the_check(monkeypatch, wf, fake_rag):
    monkeypatch.setenv("GOVASSIST_VERIFY_ANSWER", "off")
    llm = RecordingLLM(judge=NO)
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: llm)
    state = wf.run(DEMO_QUESTION)
    assert llm.kinds("judge") == [] and len(llm.kinds("answer")) == 1
    assert _steps(state, "verify_answer")[0]["status"] == "skipped"
    assert state["verification"] == {"checked": False}


def test_verify_answer_is_a_conditional_edge_back_to_synthesis(wf):
    edges = [e for e in wf.workflow_graph.get_graph().edges if e.source == "verify_answer"]
    assert edges and all(e.conditional for e in edges)
    assert {e.target for e in edges} == {"synthesize_answer", "__end__"}


def test_each_result_keeps_the_rag_subgraph_steps_for_the_ui(wf, fake_rag):
    state = wf.run(TWO_TOPIC_QUESTION)
    for result in state["results"].values():
        assert result["rag_steps"] == [{"name": "retrieve", "detail": "2 relevant"}]


# ---- compliance parameters must be stated in the question ------------------------------
INVENTED = '{"data_type": "public", "hosting_region": "eu-west", "model_type": "third_party_api"}'


def test_parameters_the_question_does_not_state_skip_the_compliance_check(monkeypatch, wf, fake_rag):
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: ScriptedLLM(extract_params=INVENTED))
    state = wf.run("How do I configure a Kubernetes horizontal pod autoscaler?")
    assert state["compliance_params"] == {} and not state["compliance_result"]
    step = _steps(state, "extract_compliance_params")[0]
    assert step["status"] == "skipped"
    unstated = "data_type, hosting_region, model_type"
    assert step["detail"] == f"{unstated} not stated in the question: compliance check skipped"


def test_the_llm_may_map_stated_parameters_to_values(monkeypatch, wf, fake_rag):
    raw = '{"data_type": "customer_pii", "hosting_region": "ap-south", "model_type": "self_hosted"}'
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: ScriptedLLM(extract_params=raw))
    state = wf.run("May we keep personal data on servers in India with an open-source model we run ourselves?")
    assert state["compliance_params"] == {
        "data_type": "customer_pii",
        "hosting_region": "ap-south",
        "model_type": "self_hosted",
    }


def test_every_evaluation_compliance_question_states_its_parameters(wf):
    import yaml

    from benchmarks.eval.run_eval import QUESTIONS_PATH

    items = yaml.safe_load(QUESTIONS_PATH.read_text(encoding="utf-8"))
    compliance = [q["question"] for q in items if q.get("expected_verdict") in ("pass", "fail")]
    assert compliance and all(wf.parsing.unstated_params(q) == [] for q in compliance)


def test_run_raises_the_failing_nodes_own_exception(monkeypatch, wf, fake_rag):
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: ScriptedLLM(answer=ConnectionError("Ollama went away")))

    with pytest.raises(ConnectionError, match="Ollama went away"):
        wf.run(DEMO_QUESTION)


def test_stream_names_the_failing_node(monkeypatch, wf, fake_rag):
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: ScriptedLLM(answer=ConnectionError("Ollama went away")))

    with pytest.raises(wf.NodeFailedError) as failure:
        list(wf.stream(DEMO_QUESTION))

    assert failure.value.node == "synthesize_answer"
    assert str(failure.value) == "ConnectionError: Ollama went away"
