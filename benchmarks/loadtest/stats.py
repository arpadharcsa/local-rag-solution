"""Latency statistics and the per-stage breakdown of the load test (USR-003-02)."""

from __future__ import annotations

import math
from collections.abc import Iterable

# Report stages, built from the workflow's ``timings`` (stage -> seconds of one run):
#   decomposition  the ``decompose`` node
#   retrieval      the RAG searches (``retrieval``)
#   llm_calls      every LLM call (``llm.<prompt_kind>``), whichever node made it
#   synthesis      the ``synthesize_answer`` node
# The node stages include the LLM calls made inside them, so the stages overlap and their
# shares of a query's latency need not add up to 100 %.
STAGES = ("decomposition", "retrieval", "llm_calls", "synthesis")
STAGE_LABELS = {
    "decomposition": "Decomposition",
    "retrieval": "Retrieval",
    "llm_calls": "LLM calls",
    "synthesis": "Synthesis",
}


def percentile(values: Iterable[float], p: float) -> float | None:
    """Nearest-rank percentile (p in 0-100); None for no values."""
    ordered = sorted(values)
    if not ordered:
        return None
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]


def latency_summary(latencies: list[float]) -> dict[str, float | None]:
    """p50, p95, p99, max and mean of the latencies (all None when there are none)."""
    if not latencies:
        return {"p50": None, "p95": None, "p99": None, "max": None, "mean": None}
    return {
        "p50": percentile(latencies, 50),
        "p95": percentile(latencies, 95),
        "p99": percentile(latencies, 99),
        "max": max(latencies),
        "mean": sum(latencies) / len(latencies),
    }


def throughput(completed: int, seconds: float) -> float:
    """Completed queries per second of wall-clock time."""
    return completed / seconds if seconds > 0 else 0.0


def stage_breakdown(timings: dict[str, float]) -> dict[str, float]:
    """One run's ``timings`` mapped to the four report stages."""
    return {
        "decomposition": float(timings.get("decompose", 0.0)),
        "retrieval": float(timings.get("retrieval", 0.0)),
        "llm_calls": float(sum(v for k, v in timings.items() if k.startswith("llm."))),
        "synthesis": float(timings.get("synthesize_answer", 0.0)),
    }


def stage_averages(runs: list[dict[str, float]]) -> dict[str, float]:
    """Average seconds per stage over the given runs' ``timings``; ``{}`` for no runs."""
    if not runs:
        return {}
    breakdowns = [stage_breakdown(t) for t in runs]
    return {s: sum(b[s] for b in breakdowns) / len(breakdowns) for s in STAGES}


def bottleneck(averages: dict[str, float]) -> str | None:
    """The stage with the largest average time, or None when nothing was measured."""
    if not averages or not any(averages.values()):
        return None
    return max(averages, key=lambda s: averages[s])


def llm_breakdown(timings: list[dict[str, float]], counts: list[dict[str, int]]) -> dict[str, dict[str, float]]:
    """Per LLM call kind, averaged over runs: calls per query, seconds per query, seconds per call.

    ``timings`` and ``counts`` are the runs' ``timings`` and ``call_counts``; kinds are the
    ``llm.<prompt_kind>`` stages, returned without the prefix, most time first.
    """
    if not timings:
        return {}
    kinds = sorted({k for t in timings for k in t if k.startswith("llm.")})
    n = len(timings)
    out = {}
    for kind in kinds:
        seconds = sum(t.get(kind, 0.0) for t in timings)
        calls = sum(c.get(kind, 0) for c in counts)
        out[kind.removeprefix("llm.")] = {
            "calls_per_query": calls / n,
            "seconds_per_query": seconds / n,
            "seconds_per_call": seconds / calls if calls else 0.0,
        }
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["seconds_per_query"]))
