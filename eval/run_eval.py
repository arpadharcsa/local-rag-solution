"""Run the evaluation set through the main workflow and score each answer (USR-003-01).

Usage (build the index first with ``python -m govassist.ingest``)::

    python -m eval.run_eval              # writes eval/results.md and eval/results.csv
    python -m eval.run_eval --judge      # also asks the LLM whether each answer is relevant

Each question runs through ``govassist.workflow.run`` on its own. A question whose run
raises, or that returns an empty answer, scores 0 with the error recorded, and the
remaining questions are still evaluated. The score is deterministic (see
:mod:`eval.scoring`); the optional ``--judge`` column never changes it.
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from eval.scoring import cited_files, score_answer

logger = logging.getLogger(__name__)

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "questions.yaml"
RESULTS_MD = EVAL_DIR / "results.md"
RESULTS_CSV = EVAL_DIR / "results.csv"
CATEGORIES = ("single-topic", "multi-topic", "compliance")
CSV_FIELDS = ("id", "category", "keyword_score", "source_score", "score", "judge", "cited_sources", "error")

RunFn = Callable[[str], dict[str, Any]]


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict[str, Any]]:
    """The evaluation items; raises ValueError naming the first malformed item."""
    items = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: expected a non-empty list of questions")
    for item in items:
        qid = item.get("id", "?") if isinstance(item, dict) else "?"
        if not isinstance(item, dict) or not str(item.get("question", "")).strip():
            raise ValueError(f"{qid}: missing question")
        if item.get("category") not in CATEGORIES:
            raise ValueError(f"{qid}: category must be one of {', '.join(CATEGORIES)}")
        if not item.get("expected_keywords"):
            raise ValueError(f"{qid}: needs at least one expected keyword")
        if not item.get("expected_sources"):
            raise ValueError(f"{qid}: needs at least one expected source")
    return items


def _judge(question: str, answer: str) -> str:
    """Optional LLM-as-judge: "yes" when the LLM grades the answer relevant, else "no"."""
    from govassist.llm import get_llm

    verdict = get_llm().invoke("grade", f"Question: {question}\n\nAnswer: {answer}")
    return "yes" if verdict.strip().lower().startswith("yes") else "no"


def evaluate_question(item: dict[str, Any], run_fn: RunFn, judge: bool = False) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": item["id"],
        "category": item["category"],
        "keyword_score": 0.0,
        "source_score": 0.0,
        "score": 0.0,
        "judge": "",
        "cited_sources": "",
        "error": "",
    }
    try:
        state = run_fn(item["question"])
    except Exception as exc:
        logger.warning("%s failed: %s: %s", item["id"], type(exc).__name__, exc)
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row
    answer = (state.get("answer") or "").strip()
    files = cited_files(state.get("sources") or [])
    row["cited_sources"] = " ".join(files)
    if not answer:
        row["error"] = "empty answer"
        return row
    row.update(score_answer(answer, files, item["expected_keywords"], item["expected_sources"]))
    if judge:
        try:
            row["judge"] = _judge(item["question"], answer)
        except Exception as exc:
            row["judge"] = f"error: {type(exc).__name__}"
    return row


def evaluate(items: list[dict[str, Any]], run_fn: RunFn, judge: bool = False) -> list[dict[str, Any]]:
    rows = []
    for item in items:
        row = evaluate_question(item, run_fn, judge)
        print(f"{row['id']}: {row['score']:.2f}{'  (' + row['error'] + ')' if row['error'] else ''}", flush=True)
        rows.append(row)
    return rows


def overall(rows: list[dict[str, Any]]) -> float:
    return sum(r["score"] for r in rows) / len(rows) if rows else 0.0


def _category_means(rows: list[dict[str, Any]]) -> dict[str, float]:
    means = {}
    for category in CATEGORIES:
        scores = [r["score"] for r in rows if r["category"] == category]
        if scores:
            means[category] = sum(scores) / len(scores)
    return means


def format_table(rows: list[dict[str, Any]], judge: bool = False) -> str:
    header = ["ID", "Category", "Keywords", "Sources", "Score"] + (["Judge"] if judge else []) + ["Error"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        cells = [r["id"], r["category"], f"{r['keyword_score']:.2f}", f"{r['source_score']:.2f}", f"{r['score']:.2f}"]
        cells += [r["judge"]] if judge else []
        cells.append(r["error"].replace("|", "/"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_results(rows: list[dict[str, Any]], mode: str, judge: bool = False) -> str:
    errors = sum(1 for r in rows if r["error"])
    by_category = ", ".join(f"{c} {m:.2f}" for c, m in _category_means(rows).items())
    return "\n".join(
        [
            "# Evaluation results",
            "",
            f"- Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            f"- LLM mode: {mode}",
            f"- Questions: {len(rows)} ({errors} with an error)",
            "- Score per question: 0.5 x expected keywords found in the answer"
            " + 0.5 x expected sources cited (case-insensitive, deterministic)",
            f"- By category: {by_category}",
            "",
            f"**Overall score: {overall(rows):.2f}**",
            "",
            format_table(rows, judge),
            "",
        ]
    )


def write_results(rows: list[dict[str, Any]], md_path: Path, csv_path: Path, mode: str, judge: bool) -> None:
    Path(md_path).write_text(render_results(rows, mode, judge), encoding="utf-8")
    with Path(csv_path).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{r[k]:.4f}" if isinstance(r[k], float) else r[k]) for k in CSV_FIELDS})


def _llm_mode() -> str:
    from govassist.llm import get_llm

    return get_llm().mode


def _workflow_run(question: str) -> dict[str, Any]:
    from govassist import workflow

    return workflow.run(question)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m eval.run_eval", description=__doc__.split("\n")[0])
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH, help="evaluation set (YAML)")
    parser.add_argument("--out", type=Path, default=RESULTS_MD, help="Markdown results file")
    parser.add_argument("--csv", type=Path, default=RESULTS_CSV, help="CSV results file")
    parser.add_argument("--judge", action="store_true", help="add an LLM-as-judge column (off by default)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, run_fn: RunFn | None = None) -> int:
    args = parse_args(argv)
    items = load_questions(args.questions)
    mode = _llm_mode()
    rows = evaluate(items, run_fn or _workflow_run, judge=args.judge)
    write_results(rows, args.out, args.csv, mode, args.judge)
    print()
    print(format_table(rows, args.judge))
    print(f"\nOverall score: {overall(rows):.2f} ({len(rows)} questions, LLM mode: {mode})")
    print(f"Results written to {args.out} and {args.csv}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    sys.exit(main())
