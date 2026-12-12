"""Evaluate the workflow on the evaluation set with Ragas metrics, tracked in a local MLflow store.

Usage (build the index first with ``python -m govassist.ingest``)::

    python -m benchmarks.eval.run_eval              # writes reports/eval/results.md and results.csv
    python -m benchmarks.eval.run_eval --ablation   # one agentic step off at a time: reports/eval/ablation.md
    docker compose --profile analytics up -d mlflow # browse and compare the runs on :5001

Each configuration is one MLflow run over every question (metrics: :mod:`benchmarks.eval.scorers`).
The ablation sets the switches of :mod:`govassist.core.config`; the compliance tool runs in every
configuration, because its verdict does not depend on them.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd

from benchmarks import REPORTS_DIR

from .questions import Question, load_questions
from .scorers import SCORERS

RESULTS_MD = REPORTS_DIR / "eval" / "results.md"
RESULTS_CSV = REPORTS_DIR / "eval" / "results.csv"
ABLATION_MD = REPORTS_DIR / "eval" / "ablation.md"
STORE_DIR = Path(__file__).resolve().parents[2] / ".mlflow"
EXPERIMENT = "govassist-eval"
METRICS = [scorer.name for scorer in SCORERS]

FULL = "Full agentic workflow"
_ALL_OFF = {
    "GOVASSIST_DECOMPOSE": "off",
    "GOVASSIST_MAX_REWRITES": "0",
    "GOVASSIST_RULE_EVIDENCE": "off",
    "GOVASSIST_VERIFY_ANSWER": "off",
}
CONFIGS: dict[str, dict[str, str]] = {
    FULL: {},
    "No decomposition": {"GOVASSIST_DECOMPOSE": "off"},
    "No query rewrites": {"GOVASSIST_MAX_REWRITES": "0"},
    "No rule evidence": {"GOVASSIST_RULE_EVIDENCE": "off"},
    "No answer verification": {"GOVASSIST_VERIFY_ANSWER": "off"},
    "Plain RAG (all of the above off)": _ALL_OFF,
}

RunFn = Callable[[str], dict[str, Any]]


# ------------------------------------------------------------------------------ evaluation
def answer_question(run_fn: RunFn, question: str) -> dict[str, Any]:
    """What the scorers read of one workflow run.

    An error is recorded instead of raised: MLflow keeps no trace of a question whose run
    raised, so it would be missing from the per-question results.
    """
    start = time.perf_counter()
    state: dict[str, Any] = {}
    error = ""
    try:
        state = run_fn(question)
    except Exception as exc:  # noqa: BLE001 - the question scores 0, the others still run
        error = f"{type(exc).__name__}: {exc}"
    return {
        "answer": (state.get("answer") or "").strip(),
        "sources": list(dict.fromkeys(source["source"] for source in state.get("sources") or [])),
        "compliance_result": state.get("compliance_result"),
        "llm_calls": sum(n for call, n in (state.get("call_counts") or {}).items() if call.startswith("llm.")),
        "seconds": time.perf_counter() - start,
        "error": error,
    }


@contextmanager
def switches(overrides: dict[str, str]) -> Iterator[None]:
    """Set the ablation switches for a block (unset ones mean on), then restore them."""
    saved = {name: os.environ.pop(name) for name in _ALL_OFF if name in os.environ}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for name in _ALL_OFF:
            os.environ.pop(name, None)
        os.environ.update(saved)


def evaluate(questions: list[Question], run_fn: RunFn, configuration: str, model: str) -> pd.DataFrame:
    """Run and score every question as one MLflow run; one row per question, in question order."""

    @mlflow.trace(name="question")
    def predict(question: str) -> dict[str, Any]:
        return answer_question(run_fn, question)

    data = [
        {"inputs": {"question": q.question}, "expectations": q.model_dump(exclude={"question"}, exclude_none=True)}
        for q in questions
    ]
    with switches(CONFIGS[configuration]), mlflow.start_run(run_name=configuration):
        mlflow.log_params({"llm_model": model, **CONFIGS[configuration]})
        result = mlflow.genai.evaluate(data=data, predict_fn=predict, scorers=SCORERS).result_df
    if result is None or len(result) != len(questions):
        raise RuntimeError(f"MLflow returned results for {0 if result is None else len(result)} questions")
    names = ["id", "category", *METRICS]
    rows = result.reindex(columns=[f"{name}/value" for name in names]).set_axis(names, axis="columns")
    rows[METRICS] = rows[METRICS].astype(float)
    rows["error"] = [outputs["error"] for outputs in result["response"]]
    return rows.sort_values("id", ignore_index=True)


# --------------------------------------------------------------------------------- reports
def _table(frame: pd.DataFrame) -> str:
    """``frame`` as a Markdown table, with a dash where a metric does not apply."""
    readable = frame.rename(columns=lambda name: name.replace("_", " ")).astype(object)
    return readable.where(readable.notna(), None).to_markdown(index=False, floatfmt=".2f", missingval="–")


def _header(title: str, model: str, rows: pd.DataFrame) -> list[str]:
    failed = rows[rows["error"] != ""]
    return [
        f"# {title}",
        "",
        f"- Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- LLM model: {model}",
        f"- Questions: {rows['id'].nunique()} (`benchmarks/eval/questions.yaml`)",
        "- Metrics: `benchmarks/eval/scorers.py`. Each value is the mean over the questions the metric applies to;"
        " a failed run scores 0.",
        f"- Failed runs: {'; '.join(failed['id'] + ' ' + failed['error']) or 'none'}",
        "",
    ]


def render_results(rows: pd.DataFrame, model: str) -> str:
    """``results.md``: the means overall and per category, then every question."""
    everything = rows.assign(category="all")
    means = pd.concat([everything, rows]).groupby("category", sort=False)[METRICS].mean().reset_index()
    lines = [*_header("Evaluation results", model, rows), "## Summary", "", _table(means), ""]
    lines += ["## Per question", "", _table(rows.drop(columns="error")), ""]
    return "\n".join(lines)


def render_ablation(rows: pd.DataFrame, model: str) -> str:
    """``ablation.md``: the means per configuration, then recall and similarity per category."""
    lines = _header("Ablation", model, rows)
    lines += ["## Summary", "", _table(rows.groupby("configuration", sort=False)[METRICS].mean().reset_index()), ""]
    for metric in ("context_recall", "semantic_similarity"):
        in_scope = rows.dropna(subset=[metric])
        per_category = in_scope.groupby(["configuration", "category"], sort=False)[metric].mean().unstack()
        lines += [f"## {metric.replace('_', ' ').capitalize()} by category", "", _table(per_category.reset_index()), ""]
    return "\n".join(lines)


# ------------------------------------------------------------------------------------- CLI
def _set_up_mlflow() -> None:
    """Use the local store, record LangGraph traces and run one question at a time."""
    STORE_DIR.mkdir(exist_ok=True)
    # Questions answered at the same time would compete for the GPU and distort ``seconds``.
    os.environ["MLFLOW_GENAI_EVAL_MAX_WORKERS"] = "1"
    # The validation would answer the first question a second time.
    os.environ["MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION"] = "true"
    mlflow.set_tracking_uri(f"sqlite:///{STORE_DIR / 'mlflow.db'}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(STORE_DIR / "artifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    mlflow.langchain.autolog()


def _load_workflow() -> RunFn:
    """The real workflow, with its cold start paid before the first timed question."""
    from govassist.api import workflow
    from govassist.core.store import warm_up

    warm_up()
    return workflow.run


def main(argv: list[str] | None = None, run_fn: RunFn | None = None) -> int:
    """Evaluate and write the reports; ``run_fn`` replaces the workflow in tests."""
    from govassist.api.llm import get_llm

    parser = argparse.ArgumentParser(prog="python -m benchmarks.eval.run_eval", description=__doc__.split("\n")[0])
    parser.add_argument("--ablation", action="store_true", help="compare the workflow with its agentic steps off")
    args = parser.parse_args(argv)

    questions, model = load_questions(), get_llm().model
    run_fn = run_fn or _load_workflow()
    _set_up_mlflow()
    if args.ablation:
        runs = [evaluate(questions, run_fn, name, model).assign(configuration=name) for name in CONFIGS]
        ABLATION_MD.write_text(render_ablation(pd.concat(runs), model), encoding="utf-8")
        print(f"Written to {ABLATION_MD}")
    else:
        rows = evaluate(questions, run_fn, FULL, model)
        RESULTS_MD.write_text(render_results(rows, model), encoding="utf-8")
        rows.to_csv(RESULTS_CSV, index=False, float_format="%.4f")
        print(f"Written to {RESULTS_MD} and {RESULTS_CSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
