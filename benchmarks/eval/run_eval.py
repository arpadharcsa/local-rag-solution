"""Run the evaluation set through the main workflow and score each answer (USR-003-01).

Usage (build the index first with ``python -m govassist.ingest``)::

    python -m benchmarks.eval.run_eval                  # writes reports/eval/results.md and results.csv
    python -m benchmarks.eval.run_eval --judge          # also asks the LLM whether each answer is faithful
    python -m benchmarks.eval.run_eval --no-retrieval   # skip the retrieval-only (one node) evaluation

Each question runs through ``govassist.api.workflow.run`` on its own. A question whose run
raises, or that returns an empty answer, scores 0 with the error recorded, and the
remaining questions are still evaluated. Scores and metrics are deterministic (see
:mod:`benchmarks.eval.scoring`); the optional ``--judge`` column never changes them.

Besides the answer score the report has: compliance verdict accuracy (status and failed
rules against the expected ones), abstention on out-of-scope questions and false
abstentions on in-scope ones, seconds per question, and a retrieval-only evaluation of
one node, the RAG subgraph, next to plain vector search and the full workflow.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from benchmarks import REPORTS_DIR
from benchmarks.eval.scoring import (
    abstained,
    actual_verdict,
    cited_files,
    out_of_scope_score,
    retrieval_metrics,
    score_answer,
    verdict_correct,
)
from govassist.core.store import RetrievedChunk

logger = logging.getLogger(__name__)

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.yaml"
RESULTS_DIR = REPORTS_DIR / "eval"
RESULTS_MD = RESULTS_DIR / "results.md"
RESULTS_CSV = RESULTS_DIR / "results.csv"
OUT_OF_SCOPE = "out-of-scope"
COMPLIANCE = "compliance"
CATEGORIES = ("single-topic", "multi-topic", COMPLIANCE, OUT_OF_SCOPE)
VERDICTS = ("pass", "fail")
CSV_FIELDS = (
    "id",
    "category",
    "keyword_score",
    "source_score",
    "score",
    "verdict",
    "verdict_ok",
    "abstained",
    "verified",
    "judge",
    "seconds",
    "cited_sources",
    "error",
)

RunFn = Callable[[str], dict[str, Any]]
SearchFn = Callable[[str], list[RetrievedChunk]]


# ------------------------------------------------------------------ question set
def load_questions(path: Path = QUESTIONS_PATH) -> list[dict[str, Any]]:
    """The evaluation items; raises ValueError naming the first malformed item."""
    items = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: expected a non-empty list of questions")
    for item in items:
        _validate_item(item)
    return items


def _validate_item(item: object) -> None:
    """Raise ValueError when one evaluation item is malformed."""
    qid = item.get("id", "?") if isinstance(item, dict) else "?"
    if not isinstance(item, dict) or not str(item.get("question", "")).strip():
        raise ValueError(f"{qid}: missing question")
    category = item.get("category")
    if category not in CATEGORIES:
        raise ValueError(f"{qid}: category must be one of {', '.join(CATEGORIES)}")
    if category == OUT_OF_SCOPE:
        if item.get("expected_sources"):
            raise ValueError(f"{qid}: an out-of-scope question has no expected sources")
        return
    _validate_expectations(qid, item)
    if category == COMPLIANCE:
        _validate_compliance(qid, item)


def _validate_expectations(qid: str, item: dict[str, Any]) -> None:
    """An in-scope item needs expected keywords and expected sources."""
    keywords = item.get("expected_keywords")
    if not keywords:
        raise ValueError(f"{qid}: needs at least one expected keyword")
    if not all(isinstance(k, str) and k.strip() for k in keywords):
        raise ValueError(f"{qid}: expected keywords must be non-empty strings (quote any with ': ')")
    if not item.get("expected_sources"):
        raise ValueError(f"{qid}: needs at least one expected source")


def _validate_compliance(qid: str, item: dict[str, Any]) -> None:
    """A compliance item needs an expected verdict and, optionally, a list of failed rules."""
    if item.get("expected_verdict") not in VERDICTS:
        raise ValueError(f"{qid}: expected_verdict must be one of {', '.join(VERDICTS)}")
    if not isinstance(item.get("expected_failed_rules", []), list):
        raise ValueError(f"{qid}: expected_failed_rules must be a list")


# ---------------------------------------------------------------- answer level
def _judge_prompt(question: str, answer: str, state: dict[str, Any]) -> str:
    """The workflow's own judge prompt over every chunk the run retrieved."""
    from govassist.api.workflow import judge_prompt

    results = state.get("results") or {}
    docs = [d for i in sorted(results) for d in results[i].get("documents", [])]
    return judge_prompt(question, answer, docs + list(state.get("rule_evidence") or []))


def _judge(question: str, answer: str, state: dict[str, Any]) -> str:
    """Optional LLM-as-judge: "yes" when the LLM finds the answer faithful to its sources."""
    from govassist.api.llm import get_llm
    from govassist.api.llm_output import is_yes

    verdict = get_llm().invoke("judge", _judge_prompt(question, answer, state))
    return "yes" if is_yes(verdict) else "no"


def _yes_no(flag: bool) -> str:
    return "yes" if flag else "no"


def evaluate_question(item: dict[str, Any], run_fn: RunFn, judge: bool = False) -> dict[str, Any]:
    """Run one evaluation item and score it; a failing run scores 0 with the error recorded."""
    out_of_scope = item["category"] == OUT_OF_SCOPE
    row: dict[str, Any] = {
        "id": item["id"],
        "category": item["category"],
        "keyword_score": None if out_of_scope else 0.0,
        "source_score": None if out_of_scope else 0.0,
        "score": 0.0,
        "verdict": "",
        "verdict_ok": "",
        "abstained": "",
        "verified": "",
        "judge": "",
        "seconds": 0.0,
        "cited_sources": "",
        "error": "",
    }
    start = time.perf_counter()
    try:
        state = run_fn(item["question"])
    except Exception as exc:  # noqa: BLE001 - a failing question scores 0, the rest still run
        logger.warning("%s failed: %s: %s", item["id"], type(exc).__name__, exc)
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row
    finally:
        row["seconds"] = time.perf_counter() - start
    answer = (state.get("answer") or "").strip()
    files = cited_files(state.get("sources") or [])
    row["cited_sources"] = " ".join(files)
    if item["category"] == COMPLIANCE:
        row["verdict"] = actual_verdict(state.get("compliance_result"))[0]
        row["verdict_ok"] = _yes_no(
            verdict_correct(state.get("compliance_result"), item["expected_verdict"], item.get("expected_failed_rules"))
        )
    if not answer:
        row["error"] = "empty answer"
        return row
    row["abstained"] = _yes_no(abstained(answer, files))
    verification = state.get("verification") or {}
    if verification.get("checked"):
        row["verified"] = _yes_no(bool(verification.get("faithful")))
    if out_of_scope:
        row["score"] = out_of_scope_score(answer, files)
    else:
        row.update(score_answer(answer, files, item["expected_keywords"], item["expected_sources"]))
    if judge:
        try:
            row["judge"] = _judge(item["question"], answer, state)
        except Exception as exc:  # noqa: BLE001 - the optional judge never fails a row
            row["judge"] = f"error: {type(exc).__name__}"
    return row


def evaluate(items: list[dict[str, Any]], run_fn: RunFn, judge: bool = False) -> list[dict[str, Any]]:
    """Evaluate every item in order, printing one progress line per question."""
    rows = []
    for item in items:
        row = evaluate_question(item, run_fn, judge)
        print(
            f"{row['id']}: {row['score']:.2f} ({row['seconds']:.1f} s)"
            f"{'  (' + row['error'] + ')' if row['error'] else ''}",
            flush=True,
        )
        rows.append(row)
    return rows


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def overall(rows: list[dict[str, Any]]) -> float:
    """The mean score of every row."""
    return _mean([r["score"] for r in rows])


def _category_means(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Mean score per category, for the categories that have rows."""
    means = {}
    for category in CATEGORIES:
        scores = [row["score"] for row in rows if row["category"] == category]
        if scores:
            means[category] = _mean(scores)
    return means


def _count(rows: list[dict[str, Any]], key: str) -> tuple[int, int]:
    """``(rows where key == "yes", rows where key was measured)``."""
    measured = [r for r in rows if r[key] in ("yes", "no")]
    return sum(1 for r in measured if r[key] == "yes"), len(measured)


def summary_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The report's headline metrics; counts are ``(yes, measured)`` pairs."""
    in_scope = [r for r in rows if r["category"] != OUT_OF_SCOPE]
    oos = [r for r in rows if r["category"] == OUT_OF_SCOPE]
    return {
        "overall": overall(rows),
        "in_scope": (_mean([r["score"] for r in in_scope]), len(in_scope)),
        "verdict": _count([r for r in rows if r["category"] == COMPLIANCE], "verdict_ok"),
        "oos_abstained": _count(oos, "abstained"),
        "false_abstentions": _count(in_scope, "abstained"),
        "judge": _count(rows, "judge"),
        "verified": _count(rows, "verified"),
        "mean_seconds": _mean([r["seconds"] for r in rows]),
        "max_seconds": max((r["seconds"] for r in rows), default=0.0),
    }


# ------------------------------------------------------- retrieval (one node)
def evaluate_retrieval(items: list[dict[str, Any]], search_fn: SearchFn, rag_fn: RunFn) -> list[dict[str, Any]]:
    """Retrieval-only metrics per in-scope question, on the question as asked.

    ``search``: plain top-k vector search. ``rag``: the RAG subgraph (search + relevance
    grading + bounded query rewriting), whose output is what the workflow cites.
    """
    rows = []
    for item in items:
        if item["category"] == OUT_OF_SCOPE:
            continue
        row: dict[str, Any] = {"id": item["id"], "category": item["category"], "error": ""}
        try:
            ranked = [d["metadata"]["source"] for d in search_fn(item["question"])]
            out = rag_fn(item["question"])
            kept = [d["metadata"]["source"] for d in out["documents"]]
        except Exception as exc:  # noqa: BLE001 - recorded per question, the rest still run
            logger.warning("%s retrieval failed: %s: %s", item["id"], type(exc).__name__, exc)
            row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
            continue
        row.update({f"search_{k}": v for k, v in retrieval_metrics(ranked, item["expected_sources"]).items()})
        row.update({f"rag_{k}": v for k, v in retrieval_metrics(kept, item["expected_sources"]).items()})
        row["rag_empty"] = 0.0 if kept else 1.0
        row["rag_rewrites"] = float(out.get("rewrites_used", 0))
        rows.append(row)
    return rows


RETRIEVAL_COLUMNS = (
    ("search_hit", "Search hit@k"),
    ("search_recall", "Search recall@k"),
    ("search_rr", "Search MRR"),
    ("rag_recall", "RAG subgraph recall"),
    ("rag_precision", "RAG subgraph precision"),
    ("rag_empty", "RAG subgraph empty"),
    ("rag_rewrites", "Rewrites per query"),
)


def format_retrieval(retrieval: list[dict[str, Any]], rows: list[dict[str, Any]]) -> str:
    """Per-category means of the retrieval metrics, with the full workflow's recall beside them."""
    ok = [r for r in retrieval if not r["error"]]
    header = ["Category", "Questions"] + [label for _, label in RETRIEVAL_COLUMNS] + ["Workflow recall"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    groups = [c for c in CATEGORIES if any(r["category"] == c for r in ok)] + ["all"]
    for group in groups:
        sel = [r for r in ok if group in ("all", r["category"])]
        ids = {r["id"] for r in sel}
        workflow_recall = _mean([r["source_score"] for r in rows if r["id"] in ids and r["source_score"] is not None])
        cells = [f"**{group}**" if group == "all" else group, str(len(sel))]
        cells += [f"{_mean([r[key] for r in sel]):.2f}" for key, _ in RETRIEVAL_COLUMNS]
        cells.append(f"{workflow_recall:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    failed = [r for r in retrieval if r["error"]]
    if failed:
        lines += ["", "Retrieval errors: " + "; ".join(f"{r['id']} {r['error']}" for r in failed)]
    return "\n".join(lines)


# ------------------------------------------------------------------- report
def _fmt(value: float | None) -> str:
    return "–" if value is None else f"{value:.2f}"


def format_table(rows: list[dict[str, Any]], judge: bool = False) -> str:
    """The per-question results as a Markdown table."""
    header = ["ID", "Category", "Keywords", "Sources", "Score", "Verdict", "Abstained"]
    header += (["Judge"] if judge else []) + ["Seconds", "Error"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        verdict = f"{r['verdict']} ({'ok' if r['verdict_ok'] == 'yes' else 'wrong'})" if r["verdict"] else ""
        cells = [
            r["id"],
            r["category"],
            _fmt(r["keyword_score"]),
            _fmt(r["source_score"]),
            f"{r['score']:.2f}",
            verdict,
            r["abstained"],
        ]
        cells += [r["judge"]] if judge else []
        cells += [f"{r['seconds']:.1f}", r["error"].replace("|", "/")]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _ratio(pair: tuple[int, int]) -> str:
    hits, total = pair
    return f"{hits}/{total}" if total else "n/a"


def format_summary(rows: list[dict[str, Any]], judge: bool = False) -> str:
    """The headline metrics as a Markdown table."""
    m = summary_metrics(rows)
    score, n_in = m["in_scope"]
    lines = [
        "| Metric | Value |",
        "|---|---|",
        f"| Answer score, in-scope questions ({n_in}) | {score:.2f} |",
        f"| Compliance verdict correct (status and failed rules) | {_ratio(m['verdict'])} |",
        f"| Out-of-scope questions abstained | {_ratio(m['oos_abstained'])} |",
        f"| False abstentions on in-scope questions | {_ratio(m['false_abstentions'])} |",
        f"| Answers the workflow's own check found supported | {_ratio(m['verified'])} |",
    ]
    if judge:
        lines.append(f"| LLM judge: answers faithful to their sources | {_ratio(m['judge'])} |")
    lines += [
        f"| Mean seconds per question | {m['mean_seconds']:.2f} |",
        f"| Max seconds per question | {m['max_seconds']:.2f} |",
    ]
    return "\n".join(lines)


def render_results(
    rows: list[dict[str, Any]], model: str, judge: bool = False, retrieval: list[dict[str, Any]] | None = None
) -> str:
    """The whole ``results.md`` report."""
    errors = sum(1 for r in rows if r["error"])
    by_category = ", ".join(f"{c} {m:.2f}" for c, m in _category_means(rows).items())
    lines = [
        "# Evaluation results",
        "",
        f"- Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- LLM model: {model}",
        f"- Questions: {len(rows)} ({errors} with an error)",
        "- Score per in-scope question: 0.5 x expected keywords found in the answer"
        " + 0.5 x expected sources cited (case-insensitive, deterministic)",
        "- Score per out-of-scope question: 1 when the answer cites nothing and says it could not answer, else 0",
        f"- By category: {by_category}",
        "",
        f"**Overall score: {overall(rows):.2f}**",
        "",
        "## Summary",
        "",
        format_summary(rows, judge),
        "",
        "## Per question",
        "",
        format_table(rows, judge),
        "",
    ]
    if retrieval:
        lines += [
            "## Retrieval only (one node: the RAG subgraph)",
            "",
            "Each in-scope question as asked, without decomposition. *Search*: plain top-k vector"
            " search. *RAG subgraph*: search + relevance grading + up to 2 query rewrites; its output"
            " is what the workflow cites. *Workflow recall*: the expected files the full workflow"
            " cited (decomposition, extra searches). Recall and precision are over expected KB files;"
            " precision is a lower bound, since files outside the expected set may be relevant too.",
            "",
            format_retrieval(retrieval, rows),
            "",
        ]
    return "\n".join(lines)


def write_results(
    rows: list[dict[str, Any]],
    md_path: Path,
    csv_path: Path,
    model: str,
    judge: bool,
    retrieval: list[dict[str, Any]] | None = None,
) -> None:
    """Write the Markdown report and the CSV of per-question rows."""
    Path(md_path).write_text(render_results(rows, model, judge, retrieval), encoding="utf-8")
    with Path(csv_path).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{r[k]:.4f}" if isinstance(r[k], float) else r[k]) for k in CSV_FIELDS})


# ----------------------------------------------------------------------- CLI
def _llm_model() -> str:
    from govassist.api.llm import get_llm

    return get_llm().model


def _warm_up() -> None:
    from govassist.core.store import warm_up

    warm_up()


def _workflow_run(question: str) -> dict[str, Any]:
    from govassist.api import workflow

    return workflow.run(question)


def _search(question: str) -> list[RetrievedChunk]:
    from govassist.core import config
    from govassist.core.store import search

    return search(question, k=config.TOP_K)


def _rag(question: str) -> dict[str, Any]:
    from govassist.api.rag.graph import rag_graph

    return rag_graph.invoke({"question": question})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options of ``python -m benchmarks.eval.run_eval``."""
    parser = argparse.ArgumentParser(prog="python -m benchmarks.eval.run_eval", description=__doc__.split("\n")[0])
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH, help="evaluation set (YAML)")
    parser.add_argument("--out", type=Path, default=RESULTS_MD, help="Markdown results file")
    parser.add_argument("--csv", type=Path, default=RESULTS_CSV, help="CSV results file")
    parser.add_argument("--judge", action="store_true", help="add an LLM-as-judge faithfulness column")
    parser.add_argument("--no-retrieval", action="store_true", help="skip the retrieval-only evaluation")
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None,
    run_fn: RunFn | None = None,
    search_fn: SearchFn | None = None,
    rag_fn: RunFn | None = None,
) -> int:
    """Run the evaluation and write the reports.

    With an injected ``run_fn`` (tests) the retrieval part runs only when ``search_fn`` and
    ``rag_fn`` are injected too.
    """
    args = parse_args(argv)
    items = load_questions(args.questions)
    model = _llm_model()
    if run_fn is None:  # the real workflow: pay the cold start before the first timed question
        _warm_up()
        run_fn, search_fn, rag_fn = _workflow_run, search_fn or _search, rag_fn or _rag
    rows = evaluate(items, run_fn, judge=args.judge)
    retrieval = None
    if not args.no_retrieval and search_fn is not None and rag_fn is not None:
        retrieval = evaluate_retrieval(items, search_fn, rag_fn)
    write_results(rows, args.out, args.csv, model, args.judge, retrieval)
    print()
    print(format_summary(rows, args.judge))
    if retrieval:
        print()
        print(format_retrieval(retrieval, rows))
    print(f"\nOverall score: {overall(rows):.2f} ({len(rows)} questions, LLM model: {model})")
    print(f"Results written to {args.out} and {args.csv}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    sys.exit(main())
