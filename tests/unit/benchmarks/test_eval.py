"""The evaluation set, the scorers, the ablation switches and the Markdown reports (no workflow, no MLflow run)."""

import os

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from benchmarks.eval import questions, run_eval, scorers
from tests.support.helpers import KB_DIR

IN_SCOPE = {
    "id": "Q01",
    "question": "Where may customer data live?",
    "category": "single-topic",
    "reference": "Only in the EU.",
    "expected_sources": ["a.md", "b.md"],
}
OUT_OF_SCOPE = {"id": "Q02", "question": "Who won?", "category": "out-of-scope", "expected_sources": []}
COMPLIANCE = {**IN_SCOPE, "category": "compliance", "expected_verdict": "fail", "expected_failed_rules": ["DR-01"]}
ABSTENTION = "No relevant sources were found, so this question could not be answered."


def _outputs(answer="Only in the EU.", sources=("a.md",), compliance_result=None, error=""):
    return {
        "answer": answer,
        "sources": list(sources),
        "compliance_result": compliance_result,
        "llm_calls": 3,
        "seconds": 1.5,
        "error": error,
    }


FAILED = _outputs(answer="", sources=(), error="RuntimeError: LLM unreachable")


# --------------------------------------------------------------------------- evaluation set
def test_the_evaluation_set_covers_every_category_with_unique_ids():
    items = questions.load_questions()
    assert 10 <= len(items) <= 20
    assert {i.category for i in items} == {"single-topic", "multi-topic", "compliance", "out-of-scope"}
    assert len({i.id for i in items}) == len(items)


def test_every_expected_source_is_a_knowledge_base_file():
    kb_files = {p.name for p in KB_DIR.rglob("*.md")}
    for item in questions.load_questions():
        assert set(item.expected_sources) <= kb_files, item.id


def test_expected_verdicts_are_what_the_compliance_tool_returns():
    """The expected verdicts are not hand-guessed: the deterministic tool agrees with them."""
    from govassist.api.compliance.tool import compliance_tool
    from tests.support.dummy_llm import DummyLLM

    compliance = [i for i in questions.load_questions() if i.category == "compliance"]
    assert len(compliance) >= 3 and {i.expected_verdict for i in compliance} == {"pass", "fail"}
    for item in compliance:
        arguments = DummyLLM().invoke_tool("request_compliance_check", item.question, compliance_tool)
        status, failed = scorers.actual_verdict(compliance_tool.invoke(arguments))
        assert status == item.expected_verdict, item.id
        assert set(failed) == set(item.expected_failed_rules), item.id


@pytest.mark.parametrize(
    ("item", "message"),
    [
        ({**IN_SCOPE, "reference": " "}, "Q01: needs a reference"),
        ({**IN_SCOPE, "expected_sources": []}, "Q01: needs a reference and at least one expected source"),
        ({**OUT_OF_SCOPE, "expected_sources": ["a.md"]}, "Q02: an out-of-scope question"),
        ({**COMPLIANCE, "expected_verdict": None}, "Q01: expected_verdict"),
        ({**IN_SCOPE, "expected_verdict": "pass"}, "Q01: expected_verdict"),
        ({**COMPLIANCE, "expected_verdict": "maybe"}, "expected_verdict"),
        ({**IN_SCOPE, "expected_keywords": ["eu"]}, "expected_keywords"),
    ],
)
def test_a_malformed_item_is_rejected(tmp_path, item, message):
    path = tmp_path / "questions.yaml"
    path.write_text(yaml.safe_dump([item]), encoding="utf-8")
    with pytest.raises(ValidationError, match=message):
        questions.load_questions(path)


# ---------------------------------------------------------------------------------- scorers
def test_context_recall_is_the_share_of_expected_files_found():
    outputs = _outputs(sources=["a.md", "x.md", "y.md"])
    assert scorers.context_recall(outputs=outputs, expectations=IN_SCOPE) == 0.5


def test_context_precision_is_the_share_of_found_files_expected():
    outputs = _outputs(sources=["a.md", "x.md", "y.md"])
    assert scorers.context_precision(outputs=outputs, expectations=IN_SCOPE) == pytest.approx(1 / 3)


QUALITY_SCORERS = [scorers.context_recall, scorers.context_precision, scorers.semantic_similarity]


@pytest.mark.parametrize("scorer", QUALITY_SCORERS, ids=lambda s: s.name)
def test_answer_quality_does_not_apply_to_out_of_scope_questions(scorer):
    assert scorer(outputs=_outputs(), expectations=OUT_OF_SCOPE) is None


@pytest.mark.parametrize(
    "scorer", [*QUALITY_SCORERS, scorers.verdict_correct, scorers.abstention_correct], ids=lambda s: s.name
)
def test_a_failed_run_scores_zero(scorer):
    assert scorer(outputs=FAILED, expectations=COMPLIANCE) == 0


def test_an_answer_without_sources_has_zero_precision():
    assert scorers.context_precision(outputs=_outputs(sources=()), expectations=IN_SCOPE) == 0.0


def _verdict(status, failed):
    rules = [{"rule_id": rule, "passed": False} for rule in failed]
    return {"status": status, "results": [*rules, {"rule_id": "OK-1", "passed": True}]}


@pytest.mark.parametrize(
    ("result", "correct"),
    [
        (_verdict("fail", ["DR-01"]), True),
        (_verdict("fail", ["DR-01", "AI-04"]), False),  # a rule too many
        (_verdict("pass", []), False),
        (None, False),  # the check was skipped
    ],
)
def test_the_verdict_needs_the_status_and_exactly_the_failed_rules(result, correct):
    assert scorers.verdict_correct(outputs=_outputs(compliance_result=result), expectations=COMPLIANCE) is correct


def test_the_verdict_applies_only_to_compliance_questions():
    assert scorers.verdict_correct(outputs=_outputs(), expectations=IN_SCOPE) is None


@pytest.mark.parametrize(
    ("answer", "sources", "expectations", "correct"),
    [
        (ABSTENTION, [], OUT_OF_SCOPE, True),
        ("It is 12 weeks.", [], OUT_OF_SCOPE, False),  # answered from nothing
        ("It is 12 weeks.", ["a.md"], OUT_OF_SCOPE, False),
        (ABSTENTION, [], IN_SCOPE, False),  # a false abstention
        ("In the EU. Could not answer: part two", ["a.md"], IN_SCOPE, True),  # a partial answer
    ],
)
def test_abstention_is_correct_only_out_of_scope(answer, sources, expectations, correct):
    outputs = _outputs(answer=answer, sources=sources)
    assert scorers.abstention_correct(outputs=outputs, expectations=expectations) is correct


def test_run_statistics():
    assert scorers.completed(outputs=_outputs()) is True and scorers.completed(outputs=FAILED) is False
    assert scorers.llm_calls(outputs=_outputs()) == 3 and scorers.llm_calls(outputs=FAILED) is None
    assert scorers.seconds(outputs=_outputs()) == 1.5


# --------------------------------------------------------------------------- running a question
def test_answer_question_reads_the_workflow_state():
    state = {
        "answer": " In the EU. ",
        "sources": [{"source": "a.md"}, {"source": "b.md"}, {"source": "a.md"}],
        "call_counts": {"llm.answer": 1, "llm.grade_batch": 2, "retrieval": 5},
    }
    outputs = run_eval.answer_question(lambda question: state, "q")
    assert outputs["answer"] == "In the EU." and outputs["sources"] == ["a.md", "b.md"]
    assert outputs["llm_calls"] == 3  # only llm.* stages count
    assert outputs["error"] == ""


def test_answer_question_records_an_error():
    def crash(question):
        raise RuntimeError("LLM unreachable")

    outputs = run_eval.answer_question(crash, "q")
    assert outputs["answer"] == "" and outputs["error"] == "RuntimeError: LLM unreachable"


def test_switches_are_set_inside_the_block_and_restored_after(monkeypatch):
    monkeypatch.setenv("GOVASSIST_DECOMPOSE", "on")
    monkeypatch.delenv("GOVASSIST_RULE_EVIDENCE", raising=False)
    with run_eval.switches({"GOVASSIST_RULE_EVIDENCE": "off"}):
        assert "GOVASSIST_DECOMPOSE" not in os.environ  # unset = on: a configuration starts from all-on
        assert os.environ["GOVASSIST_RULE_EVIDENCE"] == "off"
    assert os.environ["GOVASSIST_DECOMPOSE"] == "on" and "GOVASSIST_RULE_EVIDENCE" not in os.environ


# ---------------------------------------------------------------------------------- reports
def _rows():
    rows = pd.DataFrame([{"id": "Q01", "category": "single-topic"}, {"id": "Q02", "category": "out-of-scope"}])
    rows[run_eval.METRICS] = 1.0
    rows.loc[1, ["context_recall", "semantic_similarity"]] = None
    return rows.assign(error="")


def test_results_report_has_the_means_and_every_question():
    text = run_eval.render_results(_rows(), "dummy")
    assert "- LLM model: dummy" in text and "- Questions: 2" in text
    lines = [line.replace(" ", "") for line in text.splitlines()]
    assert any(line.startswith("|all|1.00|") for line in lines)  # a metric that does not apply is left out
    assert any(line.startswith("|Q02|out-of-scope|–|") for line in lines)


def test_reports_name_every_failed_run_and_its_error():
    rows = _rows()
    assert "- Failed runs: none" in run_eval.render_results(rows, "dummy")
    rows.loc[0, "error"] = "ConnectError: refused"
    assert "- Failed runs: Q01 ConnectError: refused" in run_eval.render_results(rows, "dummy")


def test_ablation_report_compares_the_configurations_by_category():
    rows = pd.concat([_rows().assign(configuration=name) for name in run_eval.CONFIGS])
    text = run_eval.render_ablation(rows, "dummy")
    assert "## Context recall by category" in text and "## Semantic similarity by category" in text
    assert all(text.count(f"| {name} ") == 3 for name in run_eval.CONFIGS)


def test_committed_results_cover_every_question():
    text = run_eval.RESULTS_MD.read_text(encoding="utf-8")
    assert all(f"| {item.id} " in text for item in questions.load_questions())
