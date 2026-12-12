"""Latency statistics and the time per kind of call of the load test."""

from __future__ import annotations

import math
from collections.abc import Iterable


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


def call_breakdown(timings: list[dict[str, float]], counts: list[dict[str, int]]) -> dict[str, dict[str, float]]:
    """Per kind of call, averaged over runs: calls per query, seconds per query, seconds per call.

    ``timings`` and ``counts`` are the runs' ``timings`` and ``call_counts``. The kinds are each
    LLM prompt kind (``llm.<prompt_kind>``, returned without the prefix) and ``retrieval`` (the
    searches): no call contains another, so the largest one is the bottleneck. Most time first.
    """
    if not timings:
        return {}
    stages = sorted({stage for t in timings for stage in t if stage.startswith("llm.") or stage == "retrieval"})
    n = len(timings)
    out = {}
    for stage in stages:
        seconds = sum(t.get(stage, 0.0) for t in timings)
        calls = sum(c.get(stage, 0) for c in counts)
        out[stage.removeprefix("llm.")] = {
            "calls_per_query": calls / n,
            "seconds_per_query": seconds / n,
            "seconds_per_call": seconds / calls if calls else 0.0,
        }
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["seconds_per_query"]))


def bottleneck(breakdown: dict[str, dict[str, float]]) -> str | None:
    """The kind of call with the most seconds per query, or None when nothing was measured."""
    if not breakdown:
        return None
    return max(breakdown, key=lambda kind: breakdown[kind]["seconds_per_query"])
