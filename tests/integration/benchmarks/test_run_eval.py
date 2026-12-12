"""``run_eval`` end to end: Ragas, MLflow and the embedding model are real, the workflow is a fake."""

import os

import mlflow
import pandas as pd
import pytest

from benchmarks.eval import run_eval
from benchmarks.eval.questions import load_questions

ABSTENTION = "No relevant sources were found, so this question could not be answered."
CRASHING = "Q01"


@pytest.fixture
def reports(tmp_path, monkeypatch):
    """The reports and the MLflow store in a temporary folder; MLflow's global settings are restored."""
    for name in ("MLFLOW_GENAI_EVAL_MAX_WORKERS", "MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION"):
        monkeypatch.setenv(name, "")  # so that monkeypatch removes what run_eval sets
    monkeypatch.setattr(run_eval, "STORE_DIR", tmp_path / "store")
    for name in ("RESULTS_MD", "RESULTS_CSV", "ABLATION_MD"):
        monkeypatch.setattr(run_eval, name, tmp_path / name)
    previous = mlflow.get_tracking_uri()
    yield tmp_path
    mlflow.langchain.autolog(disable=True)
    mlflow.set_tracking_uri(previous)


@pytest.fixture
def perfect_run():
    """A workflow that returns the expected answer and sources of every question."""
    items = {item.question: item for item in load_questions()}

    def run(question):
        item = items[question]
        failed = [{"rule_id": rule, "passed": False} for rule in item.expected_failed_rules]
        return {
            "answer": item.reference or ABSTENTION,
            "sources": [{"source": source} for source in item.expected_sources],
            "compliance_result": {"status": item.expected_verdict, "results": failed},
            "call_counts": {"llm.answer": 1},
        }

    return run


def test_a_crashing_question_stays_in_the_results_and_lowers_the_means(reports, perfect_run):
    crashing = next(item.question for item in load_questions() if item.id == CRASHING)

    def run(question):
        if question == crashing:
            raise RuntimeError("LLM unreachable")
        return perfect_run(question)

    assert run_eval.main([], run_fn=run) == 0

    rows = pd.read_csv(reports / "RESULTS_CSV").set_index("id")
    assert list(rows.index) == [item.id for item in load_questions()]
    assert rows.loc[CRASHING, ["context_recall", "semantic_similarity", "completed"]].tolist() == [0, 0, 0]
    assert rows["context_recall"].mean() == pytest.approx(15 / 16)
    assert rows["semantic_similarity"].mean() == pytest.approx(15 / 16, abs=1e-3)
    assert rows["abstention_correct"].mean() == pytest.approx(18 / 19, abs=1e-3)
    assert rows["verdict_correct"].mean() == 1
    assert f"Failed runs: {CRASHING} RuntimeError: LLM unreachable" in (reports / "RESULTS_MD").read_text(
        encoding="utf-8"
    )


def test_the_ablation_logs_one_run_per_configuration_under_its_switches(reports, perfect_run):
    decompose_switch = []

    def run(question):
        decompose_switch.append(os.environ.get("GOVASSIST_DECOMPOSE"))
        return perfect_run(question)

    assert run_eval.main(["--ablation"], run_fn=run) == 0

    runs = mlflow.search_runs(experiment_names=[run_eval.EXPERIMENT])
    assert set(runs["tags.mlflow.runName"]) == set(run_eval.CONFIGS)
    assert (runs["metrics.context_recall/mean"] == 1).all()
    questions = len(load_questions())
    assert decompose_switch.count("off") == 2 * questions  # "No decomposition" and plain RAG
    assert len(decompose_switch) == len(run_eval.CONFIGS) * questions
    assert "| Plain RAG" in (reports / "ABLATION_MD").read_text(encoding="utf-8")
