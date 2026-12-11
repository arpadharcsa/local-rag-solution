"""Deterministic scores and metrics for the evaluation (USR-003-01).

Answer score, in-scope questions: 0.5 x keyword fraction + 0.5 x source fraction, each in [0, 1]:

* keyword fraction: expected keywords found in the answer, case-insensitive substring match;
* source fraction: expected KB file names present among the cited sources.

Answer score, out-of-scope questions: 1 when the assistant abstained (cited nothing and
said it could not answer), else 0.

Separate metrics, never mixed into the score:

* compliance verdict: the tool's status and failed rule ids against the expected ones;
* abstention: whether an answer cites nothing and says it could not answer;
* retrieval (one node): hit@k, recall@k and reciprocal rank of the expected source files
  in a ranked list of retrieved chunks.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

_UNANSWERED = re.compile(r"could not (?:be )?answer|no relevant sources", re.I)

KEYWORD_WEIGHT = 0.5
SOURCE_WEIGHT = 0.5


def keyword_fraction(answer: str, keywords: list[str]) -> float:
    """The share of expected keywords the answer contains (case-insensitive)."""
    if not keywords:
        return 0.0
    text = (answer or "").lower()
    return sum(1 for k in keywords if k.lower() in text) / len(keywords)


def source_fraction(cited_sources: Iterable[str], expected_sources: list[str]) -> float:
    """The share of expected source files the answer cites."""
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
    """Keyword, source and weighted overall score of one in-scope answer."""
    keyword_score = keyword_fraction(answer, expected_keywords)
    source_score = source_fraction(cited_sources, expected_sources)
    return {
        "keyword_score": keyword_score,
        "source_score": source_score,
        "score": KEYWORD_WEIGHT * keyword_score + SOURCE_WEIGHT * source_score,
    }


# ------------------------------------------------------------------ abstention
def says_unanswerable(answer: str) -> bool:
    """The answer states that (part of) the question could not be answered."""
    return bool(_UNANSWERED.search(answer or ""))


def abstained(answer: str, cited_sources: Iterable[str]) -> bool:
    """A full abstention: nothing cited, and the answer says it could not answer."""
    return not list(cited_sources) and says_unanswerable(answer)


def out_of_scope_score(answer: str, cited_sources: Iterable[str]) -> float:
    """1.0 when an out-of-scope question was correctly abstained from, else 0.0."""
    return 1.0 if abstained(answer, cited_sources) else 0.0


# -------------------------------------------------------------- compliance verdict
def actual_verdict(compliance_result: dict[str, Any] | None) -> tuple[str, list[str]]:
    """``(status, failed rule ids)`` of a workflow state's ``compliance_result``.

    status is ``pass`` | ``fail``, ``skipped`` when the check did not run, or ``error``
    when the tool rejected its parameters.
    """
    result = compliance_result or {}
    if not result:
        return "skipped", []
    if "error" in result:
        return "error", []
    return result["status"], [r["rule_id"] for r in result.get("results", []) if not r["passed"]]


def verdict_correct(
    compliance_result: dict[str, Any] | None, expected_verdict: str, expected_failed_rules: Sequence[str] | None = None
) -> bool:
    """The status matches and, when given, the failed rules match exactly (order ignored)."""
    status, failed = actual_verdict(compliance_result)
    if status != expected_verdict:
        return False
    return expected_failed_rules is None or set(failed) == set(expected_failed_rules)


# ---------------------------------------------------------------- retrieval
def retrieval_metrics(ranked_sources: Sequence[str], expected_sources: Sequence[str]) -> dict[str, float]:
    """Metrics of one ranked retrieval (one KB file name per chunk, best first).

    * ``hit``: 1 when any expected file is retrieved;
    * ``recall``: fraction of the expected files retrieved;
    * ``rr``: reciprocal rank of the first chunk from an expected file (0 when none);
    * ``precision``: fraction of the retrieved chunks from an expected file (0 when none
      retrieved). The expected files are the minimum a correct answer needs, so this is
      a lower bound: other retrieved files may be relevant too.
    """
    expected = set(expected_sources)
    found = expected & set(ranked_sources)
    first = next((i for i, s in enumerate(ranked_sources, 1) if s in expected), None)
    on_target = sum(1 for s in ranked_sources if s in expected)
    return {
        "hit": 1.0 if found else 0.0,
        "recall": len(found) / len(expected) if expected else 0.0,
        "rr": 1.0 / first if first else 0.0,
        "precision": on_target / len(ranked_sources) if ranked_sources else 0.0,
    }
