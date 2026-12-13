"""Grading: which of the retrieved chunks are relevant to the question.

A chunk farther than ``GOVASSIST_GRADE_MAX_DISTANCE`` from the question is irrelevant without an
LLM call; one LLM call answers yes/no for each of the rest. A chunk is graded against the
*question*, never against a rewritten search query: a query that drifts towards generic wording
must not make an off-topic chunk "relevant".
"""

from __future__ import annotations

import logging
from typing import Literal, NamedTuple

from pydantic import RootModel

from govassist.core import config
from govassist.core.store import RetrievedChunk, embed

from ..llm import BaseLLM
from .state import RagState

logger = logging.getLogger(__name__)


class Verdicts(RootModel[list[Literal["yes", "no"]]]):
    """The ``grade_batch`` answer: a JSON list of one yes/no per chunk, in chunk order."""


class Grading(NamedTuple):
    """The chunks that are relevant to the question."""

    relevant: list[RetrievedChunk]
    how: str  # how they were chosen, for the step log
    nothing_near: bool = False  # every chunk was over the distance cap


def grade(llm: BaseLLM, state: RagState, docs: list[RetrievedChunk]) -> Grading:
    """Grade ``docs`` against the question: the distance cap first, then the LLM for the chunks within it."""
    cap = config.get_settings().grade_max_distance
    if cap is None:
        return _ask_llm(llm, state["question"], docs)
    distances = _distances_to_question(state, docs)
    near = [doc for doc, distance in zip(docs, distances, strict=True) if distance <= cap]
    if not near:
        return Grading([], f"all over the distance cap {cap:.2f}, no LLM call", nothing_near=True)
    grading = _ask_llm(llm, state["question"], near)
    far = len(docs) - len(near)
    return grading._replace(how=f"{grading.how}; {far} over the distance cap") if far else grading


def _distances_to_question(state: RagState, docs: list[RetrievedChunk]) -> list[float]:
    """Cosine distance of each chunk to the question (not to the search query)."""
    question = state["question"]
    if (state.get("query") or question) == question:
        return [doc["distance"] for doc in docs]  # Chroma already measured it against the question
    question_vector, *chunk_vectors = embed([question] + [doc["text"] for doc in docs])
    return [1.0 - float(question_vector @ vector) for vector in chunk_vectors]  # unit vectors: dot product = cosine


def _ask_llm(llm: BaseLLM, question: str, docs: list[RetrievedChunk]) -> Grading:
    """The chunks the LLM says yes to, in one call.

    An answer that does not validate, or has not exactly one verdict per chunk, keeps every
    chunk: they passed the distance cap, and the answer may use nothing but its sources.
    """
    try:
        verdicts = llm.invoke_structured("grade_batch", _grade_message(question, docs), Verdicts).root
    except ValueError as exc:  # pydantic ValidationError and LangChain OutputParserException
        logger.warning("Grading answer invalid: %s", exc)
        verdicts = []
    if len(verdicts) != len(docs):
        logger.warning("%d verdicts for %d chunks: keeping every chunk", len(verdicts), len(docs))
        return Grading(docs, "LLM answer unusable, kept all")
    return Grading([doc for doc, verdict in zip(docs, verdicts, strict=True) if verdict == "yes"], "1 LLM call")


def _grade_message(question: str, docs: list[RetrievedChunk]) -> str:
    chunks = [
        f"Chunk {n} ({doc['metadata']['source']} - {doc['metadata']['section']}): {doc['text']}"
        for n, doc in enumerate(docs, 1)
    ]
    # A small model copies the length of any example list, so the count is stated per message.
    count = f"Reply with a JSON list of exactly {len(docs)} verdicts, one per chunk 1-{len(docs)}."
    return "\n\n".join([f"Question: {question}", *chunks, count])
