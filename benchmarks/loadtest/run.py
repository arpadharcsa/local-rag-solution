"""Load test of the main workflow with latency metrics and a bottleneck report (USR-003-02).

Usage (build the index first with ``python -m govassist.ingest``)::

    python -m benchmarks.loadtest.run --queries 100 --concurrency 2 [--timeout 120] [--seed 42]

Sends ``--queries`` (50-200) questions, sampled with replacement from the evaluation set
(``benchmarks/eval/questions.yaml``), to ``govassist.api.workflow.run`` in-process from ``--concurrency``
(1-4) worker threads. A query that raises, or runs longer than ``--timeout`` seconds, is
counted as an error under its exception type (``TimeoutError`` for the timeout); latency
statistics use the successful queries only. The per-stage averages come from each run's
``timings`` and the stage with the largest average is named the main bottleneck.

Writes ``reports/loadtest/report.md`` and ``reports/loadtest/report.json``. The report's "Optimization
suggestions" section is written by hand after the run; a re-run keeps it.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmarks import REPORTS_DIR
from benchmarks.eval.run_eval import QUESTIONS_PATH, load_questions
from benchmarks.loadtest import stats

logger = logging.getLogger(__name__)

REPORT_DIR = REPORTS_DIR / "loadtest"
REPORT_MD = REPORT_DIR / "report.md"
REPORT_JSON = REPORT_DIR / "report.json"
QUERIES_RANGE = (50, 200)
CONCURRENCY_RANGE = (1, 4)
DEFAULT_QUERIES = 100
DEFAULT_CONCURRENCY = 2
DEFAULT_TIMEOUT_S = 120.0
DEFAULT_SEED = 42
SUGGESTIONS_START = "<!-- suggestions:start (hand-written; kept when the report is regenerated) -->"
SUGGESTIONS_END = "<!-- suggestions:end -->"
SUGGESTIONS_PLACEHOLDER = (
    "_To be written by the developer after the run: 1-2 concrete optimization suggestions, as list items._"
)

RunFn = Callable[[str], dict[str, Any]]


# ------------------------------------------------------------------------ CLI
def _int_in_range(name: str, low: int, high: int) -> Callable[[str], int]:
    def parse(value: str) -> int:
        try:
            number = int(value)
        except ValueError:
            number = None
        if number is None or not low <= number <= high:
            raise argparse.ArgumentTypeError(f"{name} must be an integer between {low} and {high}, got {value!r}")
        return number

    return parse


def _positive_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        number = 0.0
    if number <= 0:
        raise argparse.ArgumentTypeError(f"timeout must be a positive number of seconds, got {value!r}")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options of ``python -m benchmarks.loadtest.run``, range-checked."""
    parser = argparse.ArgumentParser(prog="python -m benchmarks.loadtest.run", description=__doc__.split("\n")[0])
    parser.add_argument(
        "--queries",
        type=_int_in_range("queries", *QUERIES_RANGE),
        default=DEFAULT_QUERIES,
        help="number of queries to send (50-200, default 100)",
    )
    parser.add_argument(
        "--concurrency",
        type=_int_in_range("concurrency", *CONCURRENCY_RANGE),
        default=DEFAULT_CONCURRENCY,
        help="worker threads (1-4, default 2)",
    )
    parser.add_argument(
        "--timeout", type=_positive_float, default=DEFAULT_TIMEOUT_S, help="per-query timeout in seconds (default 120)"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="sampling seed (default 42)")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH, help="query pool (evaluation set YAML)")
    parser.add_argument("--out", type=Path, default=REPORT_MD, help="Markdown report")
    parser.add_argument("--json", type=Path, default=REPORT_JSON, help="JSON report")
    return parser.parse_args(argv)


def sample_queries(questions: list[str], count: int, seed: int | None = DEFAULT_SEED) -> list[str]:
    """``count`` questions drawn with replacement."""
    return random.Random(seed).choices(questions, k=count)


# ---------------------------------------------------------------------- run
def run_load_test(queries: list[str], run_fn: RunFn, concurrency: int, timeout: float) -> dict[str, Any]:
    """Send every query to ``run_fn`` from ``concurrency`` threads and collect the metrics.

    A query's latency runs from when a worker starts it; one still running ``timeout``
    seconds later (or that finished later than that) is a ``TimeoutError``. A timed-out
    call cannot be killed: its thread is abandoned, so the run still ends on time.
    """
    starts: dict[int, float] = {}

    def job(index: int, question: str) -> tuple[float, dict[str, Any]]:
        starts[index] = time.perf_counter()
        state = run_fn(question)
        return time.perf_counter() - starts[index], state

    latencies: list[float] = []
    timings: list[dict[str, float]] = []
    counts: list[dict[str, int]] = []
    subtasks: list[int] = []
    failures: list[dict[str, Any]] = []
    begin = time.perf_counter()
    pool = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="loadtest")
    try:
        futures = [pool.submit(job, i, q) for i, q in enumerate(queries)]
        for i, future in enumerate(futures):
            try:
                while i not in starts and not future.done():  # queued behind busy workers
                    time.sleep(0.001)
                remaining = starts[i] + timeout - time.perf_counter() if i in starts else 0.0
                latency, state = future.result(timeout=max(remaining, 0.0))
                if latency > timeout:
                    raise TimeoutError(f"query took {latency:.2f} s, over the {timeout:g} s timeout")
            except TimeoutError as exc:
                message = str(exc) or f"no result within the {timeout:g} s timeout"
                failures.append({"index": i, "question": queries[i], "error_type": "TimeoutError", "message": message})
            except Exception as exc:  # noqa: BLE001 - every failure is counted under its type
                failures.append(
                    {
                        "index": i,
                        "question": queries[i],
                        "error_type": type(exc).__name__,
                        "message": str(exc).replace(str(Path.cwd()), "."),
                    }
                )  # no local paths in reports
            else:
                latencies.append(latency)
                timings.append(dict((state or {}).get("timings") or {}))
                counts.append(dict((state or {}).get("call_counts") or {}))
                subtasks.append(len((state or {}).get("subtasks") or []))
        duration = time.perf_counter() - begin
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    averages = stats.stage_averages(timings)
    summary = stats.latency_summary(latencies)
    mean = summary["mean"]
    return {
        "queries": len(queries),
        "concurrency": concurrency,
        "timeout_s": timeout,
        "total_duration_s": duration,
        "successes": len(latencies),
        "errors": len(failures),
        "throughput_qps": stats.throughput(len(latencies), duration),
        "latency_s": summary,
        "latencies": latencies,
        "error_types": dict(Counter(f["error_type"] for f in failures)),
        "failures": failures,
        "stage_averages_s": averages,
        "stage_share_of_latency": {s: (v / mean if mean else 0.0) for s, v in averages.items()},
        "bottleneck": stats.bottleneck(averages),
        "llm_by_kind": stats.llm_breakdown(timings, counts),
        "subtasks_per_query": sum(subtasks) / len(subtasks) if subtasks else None,
        "searches_per_query": (sum(c.get("retrieval", 0) for c in counts) / len(counts)) if counts else None,
    }


# ------------------------------------------------------------------- report
def _seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f} s"


def _kept_suggestions(path: Path) -> str:
    """The hand-written block of an existing report, or the placeholder."""
    if path.exists():
        text = path.read_text(encoding="utf-8")
        if SUGGESTIONS_START in text and SUGGESTIONS_END in text:
            start = text.index(SUGGESTIONS_START) + len(SUGGESTIONS_START)
            kept = text[start : text.index(SUGGESTIONS_END)].strip()
            if kept:
                return kept
    return SUGGESTIONS_PLACEHOLDER


def render_report(result: dict[str, Any], suggestions: str) -> str:
    """The load-test report (Markdown), with the hand-written suggestions kept."""
    lat = result["latency_s"]
    lines = [
        "# Load-test report",
        "",
        f"- Generated: {result['generated_at']}",
        f"- LLM model: {result['llm_model']}",
        f"- Queries: {result['queries']}, sampled with replacement from `benchmarks/eval/questions.yaml`"
        f" (seed {result['seed']})",
        f"- Concurrency: {result['concurrency']} worker thread(s), in-process `workflow.run`",
        f"- Per-query timeout: {result['timeout_s']:g} s",
    ]
    if result.get("warmup_s") is not None:
        lines.append(
            f"- Warm-up: the embedding model and the index were loaded before timing started "
            f"({result['warmup_s']:.2f} s, not part of any query's latency)"
        )
    lines += [
        "",
        "## Latency",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total duration | {result['total_duration_s']:.2f} s |",
        f"| Successes | {result['successes']} |",
        f"| Errors | {result['errors']} |",
        f"| Throughput | {result['throughput_qps']:.2f} successful queries/s |",
        f"| p50 latency | {_seconds(lat['p50'])} |",
        f"| p95 latency | {_seconds(lat['p95'])} |",
        f"| p99 latency | {_seconds(lat.get('p99'))} |",
        f"| Max latency | {_seconds(lat['max'])} |",
        f"| Mean latency | {_seconds(lat['mean'])} |",
        "",
        "Latency statistics are computed from the successful queries only.",
        "",
        "## Failures",
        "",
    ]
    if result["failures"]:
        lines += ["| Error type | Count |", "|---|---|"]
        lines += [f"| {t} | {n} |" for t, n in sorted(result["error_types"].items())]
        lines += [""]
        lines += [
            f"- query #{f['index'] + 1} `{f['error_type']}`: {f['message']} (question: {f['question']})"
            for f in result["failures"]
        ]
    else:
        lines.append("None.")
    lines += ["", "## Time per stage", ""]
    averages = result["stage_averages_s"]
    if averages:
        lines += ["| Stage | Average per query | Share of mean latency |", "|---|---|---|"]
        lines += [
            f"| {stats.STAGE_LABELS[s]} | {averages[s]:.3f} s | {result['stage_share_of_latency'][s]:.0%} |"
            for s in stats.STAGES
        ]
        lines += [
            "",
            "Decomposition and synthesis are node times and include the LLM calls made inside them; "
            "LLM calls sums every LLM call of the run, so the shares overlap.",
            "",
        ]
    by_kind = result.get("llm_by_kind") or {}
    if by_kind:
        mean = result["latency_s"]["mean"] or 0.0
        lines += [
            "## LLM calls by kind",
            "",
            "| Kind | Calls per query | Seconds per query | Seconds per call | Share of mean latency |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {kind} | {v['calls_per_query']:.1f} | {v['seconds_per_query']:.3f} s | "
            f"{v['seconds_per_call']:.3f} s | {(v['seconds_per_query'] / mean if mean else 0):.0%} |"
            for kind, v in by_kind.items()
        ]
        lines.append("")
    if result.get("subtasks_per_query") is not None:
        lines += [
            f"Sub-tasks per query: {result['subtasks_per_query']:.2f}; "
            f"searches per query: {result['searches_per_query']:.2f}.",
            "",
        ]
    neck = result["bottleneck"]
    if neck:
        lines.append(
            f"Main bottleneck: **{stats.STAGE_LABELS[neck]}** ({averages[neck]:.3f} s per query, "
            f"{result['stage_share_of_latency'][neck]:.0%} of the mean latency)."
        )
    else:
        lines.append("Main bottleneck: none identified (no successful query was timed).")
    lines += ["", "## Optimization suggestions", "", SUGGESTIONS_START, suggestions, SUGGESTIONS_END, ""]
    return "\n".join(lines)


def write_report(result: dict[str, Any], md_path: Path, json_path: Path) -> None:
    """Write the Markdown report (keeping its suggestions) and the JSON data."""
    suggestions = _kept_suggestions(Path(md_path))
    Path(md_path).write_text(render_report(result, suggestions), encoding="utf-8")
    data = {k: v for k, v in result.items() if k != "latencies"}
    Path(json_path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _llm_model() -> str:
    from govassist.api.llm import get_llm

    return get_llm().model


def _warm_up() -> float:
    from govassist.core.store import warm_up

    return warm_up()


def _workflow_run(question: str) -> dict[str, Any]:
    from govassist.api import workflow

    return workflow.run(question)


def main(argv: list[str] | None = None, run_fn: RunFn | None = None) -> int:
    """Run the load test and write the report; ``run_fn`` replaces the workflow in tests."""
    args = parse_args(argv)
    # The Ollama client's own request timeout, so an abandoned call ends too.
    os.environ.setdefault("GOVASSIST_LLM_REQUEST_TIMEOUT", str(args.timeout))
    questions = [item["question"] for item in load_questions(args.questions)]
    queries = sample_queries(questions, args.queries, args.seed)
    model = _llm_model()
    print(
        f"Load test: {args.queries} queries, concurrency {args.concurrency}, "
        f"timeout {args.timeout:g} s, LLM model {model}",
        flush=True,
    )

    warmup = None
    if run_fn is None:  # the real workflow: pay the one-off cold start before timing
        warmup = _warm_up()
        print(f"Warm-up: embedding model and index loaded in {warmup:.2f} s (not timed)", flush=True)

    result = run_load_test(queries, run_fn or _workflow_run, args.concurrency, args.timeout)
    result.update(
        warmup_s=warmup,
        llm_model=model,
        seed=args.seed,
        generated_at=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
    )
    write_report(result, args.out, args.json)

    lat = result["latency_s"]
    neck = result["bottleneck"]
    print(
        f"Total duration {result['total_duration_s']:.2f} s | successes {result['successes']} | "
        f"errors {result['errors']} {result['error_types'] or ''} | "
        f"throughput {result['throughput_qps']:.2f} q/s"
    )
    print(f"Latency p50 {_seconds(lat['p50'])} | p95 {_seconds(lat['p95'])} | max {_seconds(lat['max'])}")
    for stage, seconds in result["stage_averages_s"].items():
        print(f"  {stats.STAGE_LABELS[stage]:<14} {seconds:.3f} s/query")
    print(f"Bottleneck: {stats.STAGE_LABELS[neck] if neck else 'none'}")
    print(f"Report written to {args.out} and {args.json}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    sys.exit(main())
