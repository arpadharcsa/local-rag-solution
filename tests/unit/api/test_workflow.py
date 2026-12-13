"""The main LangGraph workflow.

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
from govassist.core import config
from govassist.core.timing import TimingAccumulator, use_accumulator
from tests.support.dummy_llm import DummyLLM
from tests.support.helpers import DEMO_QUESTION, collect

MAIN_NODES = {
    "decompose",
    "request_compliance_check",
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
INCIDENT_QUESTION = "Customer PII was exposed in us-east through a third-party model API: what do we do now?"
DEMO_PARAMS = {
    "data_type": "customer_pii",
    "hosting_region": "us-east",
    "model_type": "third_party_api",
    "scenario": "planned_solution",
}


def _doc(source, section, doc_type="policy"):
    return {
        "text": f"Text of {source} / {section}.",
        "metadata": {
            "source": source,
            "doc_type": doc_type,
            "title": source.removesuffix(".md").replace("-", " ").title(),
            "section": section,
        },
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
        self.calls = []  # the question of every call

    def invoke(self, inputs):
        assert set(inputs) == {"question"}  # the subgraph input contract
        question = inputs["question"]
        self.calls.append(question)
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
def fake_evidence(monkeypatch):
    """The rule-evidence search, without an index (the real one is covered by tests/e2e/test_smoke.py)."""
    from govassist.api.tools.knowledge_retrieval import tool as search_tool

    calls = []

    def search(*args, **kwargs):
        calls.append(kwargs.get("where"))
        return _fake_evidence_search(*args, **kwargs)

    monkeypatch.setattr(search_tool, "search", search)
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
    assert {e.target for e in edges} == {"run_compliance_check", "synthesize_answer"}


def test_export_mermaid_renders_every_node(wf):
    diagram = wf.export_mermaid()
    assert isinstance(diagram, str)
    for node in MAIN_NODES:
        assert node in diagram


def test_state_contract_is_documented(wf):
    from govassist.api.state import WorkflowState

    assert "govassist.api.state.WorkflowState" in wf.__doc__  # where the state keys are described
    assert {"steps", "sources", "compliance_result"} <= set(WorkflowState.__annotations__)
    for key in ("timings", "call_counts"):  # not state keys: run() adds them
        assert key in wf.run.__doc__


# ---- decomposition, research, sources -------------------------------------------------
def test_demo_question_is_decomposed_researched_and_combined(wf, fake_rag):
    state = wf.run(DEMO_QUESTION)
    assert 2 <= len(state["subtasks"]) <= 4
    assert state["subtasks"] == _dummy_subtasks(DEMO_QUESTION)
    assert sorted(state["results"]) == list(range(len(state["subtasks"])))
    # each sub-task researched independently (in parallel, so in any order), once, with its own text
    assert sorted(fake_rag.calls) == sorted(state["subtasks"])
    for result in state["results"].values():
        assert result["documents"] and result["no_relevant_sources"] is False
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


# ---- sub-tasks without sources --------------------------------------------------------
def test_empty_subtask_is_searched_once_and_the_answer_names_the_gap(monkeypatch, wf):
    subtasks = _dummy_subtasks(TWO_TOPIC_QUESTION)
    assert len(subtasks) == 2
    gap = subtasks[1]
    fake = FakeRag(empty=lambda q: q == gap)
    monkeypatch.setattr(wf.nodes, "rag_graph", fake)

    state = wf.run(TWO_TOPIC_QUESTION)

    assert sorted(fake.calls) == sorted(subtasks)  # one search per sub-task, no extra search
    assert state["results"][1]["no_relevant_sources"] is True
    assert state["unanswered"] == [gap]
    assert [s["status"] for s in _steps(state, "check_completeness")] == ["done", "failed"]
    assert "Could not answer" in state["answer"]
    assert gap in state["answer"]
    assert subtasks[0] not in state["answer"].split("Could not answer", 1)[1]


def test_every_subtask_empty_is_bounded_and_reported(monkeypatch, wf):
    fake = FakeRag(empty=lambda q: True)
    monkeypatch.setattr(wf.nodes, "rag_graph", fake)
    state = wf.run(DEMO_QUESTION)
    assert len(fake.calls) == len(state["subtasks"])
    assert all(s["status"] == "failed" for s in _steps(state, "check_completeness"))
    # research found nothing: the only sources are the documents behind the compliance verdict
    assert {s["source"] for s in state["sources"]} == {r["source"] for r in state["compliance_result"]["results"]}
    for subtask in state["subtasks"]:
        assert subtask in state["answer"]


# ---- simple questions, unusable decompositions ----------------------------------------
def test_simple_question_stays_one_subtask(wf, fake_rag):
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
        "not json at all",
        "[]",
        '{"a": 1}',
        "[1, 2]",
        '["", "  "]',
    ],
)
def test_an_unusable_decompose_answer_falls_back_to_one_subtask(monkeypatch, wf, fake_rag, decompose_output):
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


@pytest.mark.parametrize(
    ("kind", "node"), [("decompose", "decompose"), ("request_compliance_check", "request_compliance_check")]
)
def test_an_unreachable_llm_fails_the_node_instead_of_degrading_the_answer(monkeypatch, wf, fake_rag, kind, node):
    llm = ScriptedLLM(**{kind: ConnectionError("Ollama went away")})
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: llm)

    with pytest.raises(wf.NodeFailedError, match="Ollama went away") as failure:
        collect(wf.stream(DEMO_QUESTION))

    assert failure.value.node == node


# ---- the compliance check -------------------------------------------------------------
def test_demo_question_runs_the_compliance_tool_and_cites_its_rules(wf, fake_rag):
    state = wf.run(DEMO_QUESTION)
    assert state["compliance_params"] == DEMO_PARAMS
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
    from govassist.api.tools import compliance_tool

    calls = []

    class Spy:
        def invoke(self, params):
            calls.append(params)
            return compliance_tool.invoke(params)

    monkeypatch.setattr(wf.nodes, "compliance_tool", Spy())
    wf.run(DEMO_QUESTION)
    assert calls == [DEMO_PARAMS]


@pytest.mark.parametrize("question", [TWO_TOPIC_QUESTION, SIMPLE_QUESTION])
def test_compliance_is_skipped_without_all_three_parameters(wf, fake_rag, question):
    state = wf.run(question)
    assert state["compliance_params"] == {}
    assert state["compliance_result"] is None
    assert "run_compliance_check" not in _names(state)
    request = _steps(state, "request_compliance_check")
    assert len(request) == 1 and request[0]["status"] == "skipped"


def test_compliance_is_skipped_when_the_model_does_not_call_the_tool(monkeypatch, wf, fake_rag):
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: ScriptedLLM(request_compliance_check="null"))
    state = wf.run(DEMO_QUESTION)  # states all three parameters, so the model is asked
    assert state["compliance_params"] == {} and state["compliance_result"] is None
    assert "run_compliance_check" not in _names(state)
    (request,) = _steps(state, "request_compliance_check")
    assert request["status"] == "skipped" and "did not call the compliance tool" in request["detail"]


@pytest.mark.parametrize(
    "arguments",
    [
        "{}",
        '{"data_type": "customer_pii", "hosting_region": "mars-north", "model_type": "self_hosted"}',
        '{"data_type": "customer_pii", "hosting_region": "", "model_type": "self_hosted"}',
        '{"data_type": "customer_pii", "model_type": "self_hosted"}',
    ],
)
def test_a_tool_call_with_invalid_arguments_skips_compliance(monkeypatch, wf, fake_rag, arguments):
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: ScriptedLLM(request_compliance_check=arguments))
    state = wf.run(DEMO_QUESTION)
    assert state["compliance_params"] == {} and state["compliance_result"] is None
    assert "run_compliance_check" not in _names(state)
    (request,) = _steps(state, "request_compliance_check")
    assert request["status"] == "skipped" and "invalid arguments" in request["detail"]


def test_the_compliance_tool_is_the_tool_offered_to_the_model(monkeypatch, wf, fake_rag):
    from govassist.api.tools import compliance_tool

    offered = []

    class ToolRecordingLLM(DummyLLM):
        def _complete_tool_call(self, prompt_kind, prompt, tool):
            offered.append((prompt, tool))
            return super()._complete_tool_call(prompt_kind, prompt, tool)

    monkeypatch.setattr(wf.nodes, "get_llm", ToolRecordingLLM)
    wf.run(DEMO_QUESTION)
    assert offered == [(DEMO_QUESTION, compliance_tool)]


def test_the_arguments_of_the_models_tool_call_are_used(monkeypatch, wf, fake_rag):
    raw = '{"data_type": "public", "hosting_region": "eu-west", "model_type": "self_hosted"}'
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: ScriptedLLM(request_compliance_check=raw))
    state = wf.run(DEMO_QUESTION)
    expected = {"data_type": "public", "hosting_region": "eu-west", "model_type": "self_hosted"}
    assert state["compliance_params"] == {**expected, "scenario": "planned_solution"}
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
        "request_compliance_check",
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
    for stage in MAIN_NODES | {"llm.decompose", "llm.request_compliance_check", "llm.answer"}:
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
        "compliance_params",
        "compliance_result",
        "unanswered",
        "answer",
        "sources",
        "steps",
        "timings",
        "call_counts",
    ):
        assert key in state
    assert state["question"] == SIMPLE_QUESTION


def test_stream_yields_one_update_event_per_node_run(wf, fake_rag):
    events = collect(wf.stream(DEMO_QUESTION))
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
    assert final["answer"].strip()
    assert "timings" not in final  # the totals come only with run()'s result
    assert events[-1]["verify_answer"]["answer_feedback"] is None


def test_call_counts_count_llm_calls_and_searches_per_run(wf, fake_rag):
    state = wf.run(DEMO_QUESTION)
    counts = state["call_counts"]
    assert counts["llm.decompose"] == 1 and counts["llm.request_compliance_check"] == 1 and counts["llm.answer"] == 1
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
    from govassist.api.tools.knowledge_retrieval import tool as search_tool

    queries = []

    def search(q, k=4, chroma_dir=None, where=None):
        queries.append((where["source"], q))
        return []

    monkeypatch.setattr(search_tool, "search", search)
    state = wf.run(DEMO_QUESTION)
    for source, query in queries:
        for rule in state["compliance_result"]["results"]:
            if rule["source"] == source:
                assert rule["explanation"] in query


def test_no_compliance_check_means_no_rule_evidence(wf, fake_rag, fake_evidence):
    state = wf.run(TWO_TOPIC_QUESTION)  # no compliance parameters
    assert fake_evidence == [] and state["rule_evidence"] == []
    assert "collect_rule_evidence" not in _names(state)


def test_a_parameter_the_tool_rejects_is_a_failure_of_the_compliance_node(monkeypatch, wf, fake_rag):
    monkeypatch.setattr(
        wf.nodes, "checked_arguments", lambda arguments, question: {**DEMO_PARAMS, "data_type": "secret"}
    )

    with pytest.raises(wf.NodeFailedError, match="data_type") as failure:
        collect(wf.stream(DEMO_QUESTION))

    assert failure.value.node == "run_compliance_check"


# ---- ablation switches (benchmarks/eval/run_eval.py) ------------------------------------
def test_decompose_off_keeps_the_question_whole_without_an_llm_call(monkeypatch, wf, fake_rag):
    monkeypatch.setenv("GOVASSIST_DECOMPOSE", "off")
    state = wf.run(DEMO_QUESTION)
    assert state["subtasks"] == [DEMO_QUESTION] and fake_rag.calls == [DEMO_QUESTION]
    assert "llm.decompose" not in state["call_counts"]


def test_rule_evidence_off_skips_the_evidence_search(monkeypatch, wf, fake_rag, fake_evidence):
    monkeypatch.setenv("GOVASSIST_RULE_EVIDENCE", "0")
    state = wf.run(DEMO_QUESTION)
    assert fake_evidence == [] and state["rule_evidence"] == []
    assert _steps(state, "collect_rule_evidence")[0]["status"] == "skipped"
    assert state["compliance_result"]["status"] == "fail"  # the verdict itself does not depend on it


# ---- verify_answer: the grounding check ----------------------------------------------
INVENTED_CITATION = "Per invented-policy.md, anything goes."  # cites a file no search returned
GROUNDED_ANSWER = "Per data-residency-policy.md, customer data stays in the EU."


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
    llm = RecordingLLM(answer=GROUNDED_ANSWER)
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: llm)
    state = wf.run(SIMPLE_QUESTION)
    assert len(llm.kinds("answer")) == 1
    assert state["answer_attempts"] == 1 and state["answer_feedback"] is None
    assert state["answer"] == GROUNDED_ANSWER
    assert _steps(state, "verify_answer")[0]["status"] == "done"


def test_an_unsupported_answer_is_rewritten_once_with_the_feedback(monkeypatch, wf, fake_rag):
    llm = RecordingLLM(answer=[INVENTED_CITATION, GROUNDED_ANSWER])
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: llm)
    state = wf.run(SIMPLE_QUESTION)
    answers = llm.kinds("answer")
    assert len(answers) == 2
    assert "A previous draft was rejected" not in answers[0]
    assert "A previous draft was rejected: it cites invented-policy.md, which no search returned" in answers[1]
    assert [s["status"] for s in _steps(state, "verify_answer")] == ["retry", "done"]
    assert "rewritten after verification" in _steps(state, "synthesize_answer")[-1]["detail"]
    assert state["answer_attempts"] == 2 and state["answer_feedback"] is None
    assert wf.UNVERIFIED_NOTE not in state["answer"]


def test_an_answer_still_unsupported_after_the_rewrite_is_flagged_not_looped(monkeypatch, wf, fake_rag):
    llm = RecordingLLM(answer=INVENTED_CITATION)
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: llm)
    state = wf.run(SIMPLE_QUESTION)
    assert len(llm.kinds("answer")) == config.MAX_ANSWER_DRAFTS == 2
    assert [s["status"] for s in _steps(state, "verify_answer")] == ["retry", "failed"]
    assert state["answer_feedback"] == "it cites invented-policy.md, which no search returned"
    assert state["answer"].endswith(wf.UNVERIFIED_NOTE)


def test_an_answer_that_names_no_source_is_rewritten(monkeypatch, wf, fake_rag):
    llm = RecordingLLM(answer=["Customer data stays in the EU.", GROUNDED_ANSWER])
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: llm)
    state = wf.run(SIMPLE_QUESTION)
    assert "A previous draft was rejected: it names none of its sources" in llm.kinds("answer")[1]
    assert [s["status"] for s in _steps(state, "verify_answer")] == ["retry", "done"]
    assert state["answer"] == GROUNDED_ANSWER


def test_naming_the_title_of_a_source_document_counts_as_a_citation(monkeypatch, wf, fake_rag):
    llm = RecordingLLM(answer="As the Data Residency Policy says, customer data stays in the EU.")
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: llm)
    state = wf.run(SIMPLE_QUESTION)
    assert len(llm.kinds("answer")) == 1 and state["answer_feedback"] is None


def test_an_answer_that_still_names_no_source_is_flagged(monkeypatch, wf, fake_rag):
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: ScriptedLLM(answer="Customer data stays in the EU."))
    state = wf.run(SIMPLE_QUESTION)
    assert state["answer_attempts"] == 2 and state["answer_feedback"] == "it names none of its sources"
    assert state["answer"].endswith(wf.UNVERIFIED_NOTE)


def test_nothing_retrieved_needs_no_answer_call(monkeypatch, wf):
    monkeypatch.setattr(wf.nodes, "rag_graph", FakeRag(empty=lambda q: True))
    llm = RecordingLLM(answer="Argentina won it (2022_FIFA_World_Cup_Final.txt).")
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: llm)
    state = wf.run("Who won the 2022 FIFA World Cup?")
    assert llm.kinds("answer") == []  # a fixed abstention, nothing to invent
    assert state["answer_feedback"] is None
    assert state["answer"].startswith(wf.NO_SOURCES_ANSWER) and "Could not answer: " in state["answer"]
    assert state["sources"] == []
    assert "no LLM call" in _steps(state, "synthesize_answer")[0]["detail"]


def test_verify_answer_off_skips_the_check(monkeypatch, wf, fake_rag):
    monkeypatch.setenv("GOVASSIST_VERIFY_ANSWER", "off")
    llm = RecordingLLM(answer=INVENTED_CITATION)
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: llm)
    state = wf.run(SIMPLE_QUESTION)
    assert len(llm.kinds("answer")) == 1
    assert _steps(state, "verify_answer")[0]["status"] == "skipped"
    assert state["answer"] == INVENTED_CITATION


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
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: ScriptedLLM(request_compliance_check=INVENTED))
    state = wf.run("How do I configure a Kubernetes horizontal pod autoscaler?")
    assert state["compliance_params"] == {} and not state["compliance_result"]
    step = _steps(state, "request_compliance_check")[0]
    assert step["status"] == "skipped"
    unstated = "data_type, hosting_region, model_type"
    assert step["detail"] == f"{unstated} not stated in the question: compliance check skipped"
    assert "llm.request_compliance_check" not in state["call_counts"]  # nothing to ask the model


@pytest.mark.parametrize(
    ("question", "unstated"),
    [
        ("Which model lets us process customer data?", ["hosting_region"]),  # "us" is the pronoun
        ("May we run a model on customer data in the US?", []),
        ("may we run a model on customer data in the us?", []),
        ("May we run a model on customer data in us-east?", []),
    ],
)
def test_us_is_a_hosting_region_only_when_it_names_the_country(wf, question, unstated):
    assert wf.parsing.unstated_params(question) == unstated


def test_the_llm_may_map_stated_parameters_to_values(monkeypatch, wf, fake_rag):
    raw = '{"data_type": "customer_pii", "hosting_region": "ap-south", "model_type": "self_hosted"}'
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: ScriptedLLM(request_compliance_check=raw))
    state = wf.run("May we keep personal data on servers in India with an open-source model we run ourselves?")
    assert state["compliance_params"] == {
        "data_type": "customer_pii",
        "hosting_region": "ap-south",
        "model_type": "self_hosted",
        "scenario": "planned_solution",
    }


# ---- scenario: an incident is checked against the incident rules -----------------------
def test_an_incident_question_is_checked_against_the_incident_rules(wf, fake_rag):
    state = wf.run(INCIDENT_QUESTION)
    assert state["compliance_params"]["scenario"] == "incident"
    failed = {r["rule_id"] for r in state["compliance_result"]["results"] if not r["passed"]}
    assert {"IR-01", "IR-02"} <= failed
    assert "scenario=incident" in _steps(state, "request_compliance_check")[0]["detail"]


def test_a_plan_question_is_not_checked_against_the_incident_rules(wf, fake_rag):
    state = wf.run(DEMO_QUESTION)  # mentions "incident runbooks", but describes a plan
    ids = {r["rule_id"] for r in state["compliance_result"]["results"]}
    assert not ids & {"IR-01", "IR-02"}


def test_an_incident_the_question_does_not_describe_is_checked_as_a_plan(monkeypatch, wf, fake_rag):
    raw = json.dumps({**DEMO_PARAMS, "model_type": "self_hosted", "scenario": "incident"})
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: ScriptedLLM(request_compliance_check=raw))
    state = wf.run("Can we process customer data in us-east with a self-hosted model?")
    assert state["compliance_params"]["scenario"] == "planned_solution"


def test_an_invalid_scenario_from_the_llm_skips_compliance(monkeypatch, wf, fake_rag):
    raw = json.dumps({**DEMO_PARAMS, "scenario": "audit"})
    monkeypatch.setattr(wf.nodes, "get_llm", lambda: ScriptedLLM(request_compliance_check=raw))
    state = wf.run(INCIDENT_QUESTION)
    assert state["compliance_params"] == {} and not state["compliance_result"]


def test_every_evaluation_compliance_question_states_its_parameters(wf):
    import yaml

    from benchmarks.eval.questions import QUESTIONS_PATH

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
        collect(wf.stream(DEMO_QUESTION))

    assert failure.value.node == "synthesize_answer"
    assert str(failure.value) == "ConnectionError: Ollama went away"
