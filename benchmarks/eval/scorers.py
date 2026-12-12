"""The evaluation's scorers: Ragas metrics, and the checks specific to this assistant.

MLflow calls each scorer with a question's ``outputs`` (:func:`benchmarks.eval.run_eval.answer_question`)
and ``expectations`` (the fields of :class:`benchmarks.eval.questions.Question`). ``None`` means the
scorer does not apply to the question and leaves it out of the mean. A run that failed, or
gave no answer, scores 0 wherever a scorer applies.

None of them calls an LLM: llama3.2:3b cannot judge answers reliably (README, "Evaluation results").
"""

from __future__ import annotations

from functools import cache
from typing import Any

from mlflow.genai.scorers import scorer
from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall
from ragas.metrics.base import SingleTurnMetric
from ragas.metrics.collections import SemanticSimilarity

from govassist.core import config

from .questions import COMPLIANCE, OUT_OF_SCOPE

UNANSWERED = ("could not answer", "could not be answered", "no relevant sources")

Fields = dict[str, Any]


# -------------------------------------------------------------------------- Ragas metrics
@scorer
def context_recall(outputs: Fields, expectations: Fields) -> float | None:
    """The share of the expected KB files that the answer's sources contain."""
    return _score_files(IDBasedContextRecall(), outputs, expectations)


@scorer
def context_precision(outputs: Fields, expectations: Fields) -> float | None:
    """The share of the answer's source files that are expected ones.

    A lower bound: the expected files are the minimum a correct answer needs, others may be relevant too.
    """
    return _score_files(IDBasedContextPrecision(), outputs, expectations)


def _score_files(metric: SingleTurnMetric, outputs: Fields, expectations: Fields) -> float | None:
    if expectations["category"] == OUT_OF_SCOPE:
        return None
    if not outputs["answer"] or not outputs["sources"]:
        return 0.0
    sample = SingleTurnSample(
        retrieved_context_ids=outputs["sources"], reference_context_ids=expectations["expected_sources"]
    )
    return float(metric.single_turn_score(sample))


@scorer
def semantic_similarity(outputs: Fields, expectations: Fields) -> float | None:
    """The cosine similarity of the answer and the reference answer.

    It accepts a paraphrase, but hardly notices a single wrong fact such as "60 days" for "30 days".
    """
    if expectations["category"] == OUT_OF_SCOPE:
        return None
    if not outputs["answer"]:
        return 0.0
    return float(_similarity().score(reference=expectations["reference"], response=outputs["answer"]).value)


@cache
def _similarity() -> SemanticSimilarity:
    return SemanticSimilarity(embeddings=HuggingFaceEmbeddings(model=config.EMBEDDING_MODEL))


# ------------------------------------------------------------------ this assistant's checks
def actual_verdict(compliance_result: Fields | None) -> tuple[str, list[str]]:
    """``(status, failed rule ids)`` of the compliance tool; the status is ``skipped`` when it did not run."""
    if not compliance_result:
        return "skipped", []
    return compliance_result["status"], [r["rule_id"] for r in compliance_result["results"] if not r["passed"]]


@scorer
def verdict_correct(outputs: Fields, expectations: Fields) -> bool | None:
    """The compliance tool returned the expected status and exactly the expected failed rules."""
    if expectations["category"] != COMPLIANCE:
        return None
    status, failed = actual_verdict(outputs["compliance_result"])
    return status == expectations["expected_verdict"] and set(failed) == set(expectations["expected_failed_rules"])


@scorer
def abstention_correct(outputs: Fields, expectations: Fields) -> bool:
    """The assistant declined an out-of-scope question, or answered an in-scope one.

    Declining means citing nothing and saying that the question could not be answered.
    """
    answer = outputs["answer"].lower()
    if not answer:
        return False
    abstained = not outputs["sources"] and any(phrase in answer for phrase in UNANSWERED)
    return abstained == (expectations["category"] == OUT_OF_SCOPE)


# ------------------------------------------------------------------------- run statistics
@scorer
def completed(outputs: Fields) -> bool:
    """The run raised no error and gave an answer."""
    return bool(outputs["answer"])


@scorer(aggregations=["mean", "max"])
def seconds(outputs: Fields) -> float:
    """How long the workflow took."""
    return outputs["seconds"]


@scorer
def llm_calls(outputs: Fields) -> int | None:
    """How many LLM calls the workflow made; unknown for a failed run."""
    return None if outputs["error"] else outputs["llm_calls"]


SCORERS = [
    context_recall,
    context_precision,
    semantic_similarity,
    verdict_correct,
    abstention_correct,
    completed,
    seconds,
    llm_calls,
]
