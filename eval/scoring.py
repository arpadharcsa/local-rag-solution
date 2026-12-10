"""Deterministic per-question score (USR-003-01).

score = 0.5 x keyword fraction + 0.5 x source fraction, each in [0, 1]:

* keyword fraction: expected keywords found in the answer, case-insensitive substring match;
* source fraction: expected KB file names present among the cited sources.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

KEYWORD_WEIGHT = 0.5
SOURCE_WEIGHT = 0.5


def keyword_fraction(answer: str, keywords: list[str]) -> float:
    if not keywords:
        return 0.0
    text = (answer or "").lower()
    return sum(1 for k in keywords if k.lower() in text) / len(keywords)


def source_fraction(cited_sources: Iterable[str], expected_sources: list[str]) -> float:
    if not expected_sources:
        return 0.0
    cited = set(cited_sources)
    return sum(1 for s in expected_sources if s in cited) / len(expected_sources)


def cited_files(sources: list[dict[str, Any]]) -> list[str]:
    """The distinct KB file names of a workflow state's ``sources``, in order."""
    return list(dict.fromkeys(s["source"] for s in sources or []))


def score_answer(
    answer: str,
    cited_sources: Iterable[str],
    expected_keywords: list[str],
    expected_sources: list[str],
) -> dict[str, float]:
    keyword_score = keyword_fraction(answer, expected_keywords)
    source_score = source_fraction(cited_sources, expected_sources)
    return {
        "keyword_score": keyword_score,
        "source_score": source_score,
        "score": KEYWORD_WEIGHT * keyword_score + SOURCE_WEIGHT * source_score,
    }
