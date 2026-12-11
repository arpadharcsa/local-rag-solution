"""Ablation: what each agentic step contributes, measured on the evaluation set.

Usage (build the index first with ``python -m govassist.ingest``)::

    python -m benchmarks.eval.ablation                          # writes reports/eval/ablation.md
    python -m benchmarks.eval.ablation --configs full,plain_rag

Every configuration runs the whole evaluation set through ``govassist.api.workflow.run`` with
some agentic steps switched off through the ablation switches of
:mod:`govassist.core.config` (environment variables, read at call time). The compliance tool
runs in every configuration: its verdict is deterministic and does not depend on them.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmarks.eval.run_eval import (
    COMPLIANCE,
    OUT_OF_SCOPE,
    QUESTIONS_PATH,
    RESULTS_DIR,
    _llm_model,
    _mean,
    _ratio,
    _warm_up,
    _workflow_run,
    evaluate,
    load_questions,
    summary_metrics,
)

logger = logging.getLogger(__name__)

ABLATION_MD = RESULTS_DIR / "ablation.md"
_ALL_OFF = {
    "GOVASSIST_DECOMPOSE": "off",
    "GOVASSIST_MAX_REWRITES": "0",
    "GOVASSIST_EXTRA_SEARCH": "off",
    "GOVASSIST_RULE_EVIDENCE": "off",
    "GOVASSIST_VERIFY_ANSWER": "off",
}
CONFIGS: dict[str, tuple[str, dict[str, str]]] = {
    "full": ("Full agentic workflow", {}),
    "no_decompose": ("No decomposition", {"GOVASSIST_DECOMPOSE": "off"}),
    "no_retries": (
        "No corrective retrieval (no rewrites, no extra search)",
        {"GOVASSIST_MAX_REWRITES": "0", "GOVASSIST_EXTRA_SEARCH": "off"},
    ),
    "no_rule_evidence": ("No rule evidence", {"GOVASSIST_RULE_EVIDENCE": "off"}),
    "no_verify": ("No answer verification", {"GOVASSIST_VERIFY_ANSWER": "off"}),
    "plain_rag": ("Plain RAG: retrieve, grade, answer (all of the above off)", _ALL_OFF),
}
SWITCHES = tuple(_ALL_OFF)

RunFn = Callable[[str], dict[str, Any]]


@contextmanager
def switches(overrides: dict[str, str]) -> Iterator[None]:
    """Set the ablation switches for a block (unset ones mean on), then restore them."""
    saved = {name: os.environ.get(name) for name in SWITCHES}
    try:
        for name in SWITCHES:
            os.environ.pop(name, None)
        os.environ.update(overrides)
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _llm_calls(state: dict[str, Any]) -> int:
    return sum(n for stage, n in (state.get("call_counts") or {}).items() if stage.startswith("llm."))


def run_config(items: list[dict[str, Any]], run_fn: RunFn, overrides: dict[str, str]) -> dict[str, Any]:
    """Evaluate ``items`` under ``overrides``; the summary metrics plus LLM calls per question."""
    calls: list[int] = []

    def counted(question: str) -> dict[str, Any]:
        state = run_fn(question)
        calls.append(_llm_calls(state))
        return state

    with switches(overrides):
        rows = evaluate(items, counted)
    in_scope = [r for r in rows if r["category"] != OUT_OF_SCOPE]
    metrics = summary_metrics(rows)
    by_category = {
        c: _mean([r["score"] for r in rows if r["category"] == c]) for c in ("single-topic", "multi-topic", COMPLIANCE)
    }
    return {
        **metrics,
        "by_category": by_category,
        "workflow_recall": _mean([r["source_score"] for r in in_scope if r["source_score"] is not None]),
        "llm_calls": _mean([float(c) for c in calls]),
        "errors": sum(1 for r in rows if r["error"]),
    }


def render(results: dict[str, dict[str, Any]], model: str, n_questions: int) -> str:
    """The ablation report (Markdown): one row per configuration."""
    header = [
        "Configuration",
        "In-scope score",
        "Single-topic",
        "Multi-topic",
        "Compliance",
        "Workflow recall",
        "Out-of-scope abstained",
        "False abstentions",
        "Mean s / question",
        "LLM calls / question",
        "Errors",
    ]
    lines = [
        "# Ablation",
        "",
        f"- Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- LLM model: {model}",
        f"- Questions: {n_questions} (`benchmarks/eval/questions.yaml`), scored as in `reports/eval/results.md`",
        f"- Switches: {', '.join(f'`{name}`' for name in SWITCHES)}"
        " (see `packages/core/src/govassist/core/config.py`);"
        " the compliance tool runs in every configuration",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    for key, r in results.items():
        cats = r["by_category"]
        cells = [
            CONFIGS[key][0],
            f"{r['in_scope'][0]:.2f}",
            f"{cats['single-topic']:.2f}",
            f"{cats['multi-topic']:.2f}",
            f"{cats[COMPLIANCE]:.2f}",
            f"{r['workflow_recall']:.2f}",
            _ratio(r["oos_abstained"]),
            _ratio(r["false_abstentions"]),
            f"{r['mean_seconds']:.2f}",
            f"{r['llm_calls']:.1f}",
            str(r["errors"]),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options of ``python -m benchmarks.eval.ablation``."""
    parser = argparse.ArgumentParser(prog="python -m benchmarks.eval.ablation", description=__doc__.split("\n")[0])
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH, help="evaluation set (YAML)")
    parser.add_argument("--out", type=Path, default=ABLATION_MD, help="Markdown results file")
    parser.add_argument("--configs", default=",".join(CONFIGS), help=f"comma-separated subset of: {', '.join(CONFIGS)}")
    args = parser.parse_args(argv)
    args.configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = [c for c in args.configs if c not in CONFIGS]
    if unknown or not args.configs:
        parser.error(f"unknown configuration(s): {', '.join(unknown) or '(none given)'}")
    return args


def main(argv: list[str] | None = None, run_fn: RunFn | None = None) -> int:
    """Run every ablation configuration and write the report; ``run_fn`` replaces the workflow in tests."""
    args = parse_args(argv)
    items = load_questions(args.questions)
    model = _llm_model()
    if run_fn is None:
        _warm_up()
        run_fn = _workflow_run
    results = {}
    for key in args.configs:
        print(f"== {key}: {CONFIGS[key][0]}", flush=True)
        results[key] = run_config(items, run_fn, CONFIGS[key][1])
    text = render(results, model, len(items))
    args.out.write_text(text, encoding="utf-8")
    print()
    print(text)
    print(f"Written to {args.out}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    sys.exit(main())
