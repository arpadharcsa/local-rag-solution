"""Grading: which of the retrieved chunks are relevant to the question.

A chunk farther than ``GOVASSIST_GRADE_MAX_DISTANCE`` from the question is irrelevant without an
LLM call; the LLM answers yes/no for the rest. A chunk is graded against the *question*, never
against a rewritten search query: a query that drifts towards generic wording must not make an
off-topic chunk "relevant".
"""

from __future__ import annotations

import logging
from typing import Literal, NamedTuple

from pydantic import RootModel

from govassist.core import config
from govassist.core.store import RetrievedChunk, embed

from ..llm import BaseLLM, Verdict
from .state import RagState

logger = logging.getLogger(__name__)


class Verdicts(RootModel[list[Literal["yes", "no"]]]):
    """The ``grade_batch`` answer: a JSON list of one yes/no per chunk, in chunk order."""


class Grading(NamedTuple):
    """The relevance of some chunks to the question."""

    verdicts: list[bool]  # one per chunk, in chunk order
    how: str  # how the verdicts were obtained, for the step log
    nothing_near: bool = False  # every chunk was over the distance cap


def grade(llm: BaseLLM, state: RagState, docs: list[RetrievedChunk]) -> Grading:
    """Grade ``docs`` against the question: the distance cap first, then the LLM for the chunks within it."""
    question = state["question"]
    cap = config.get_settings().grade_max_distance
    if cap is None:
        return _ask_llm(llm, question, docs)
    near = [i for i, distance in enumerate(_distances_to_question(state, docs)) if distance <= cap]
    if not near:
        how = f"all over the distance cap {cap:.2f}, no LLM call"
        return Grading([False] * len(docs), how, nothing_near=True)
    near_grading = _ask_llm(llm, question, [docs[i] for i in near])
    relevant = {i for i, verdict in zip(near, near_grading.verdicts, strict=True) if verdict}
    far = len(docs) - len(near)
    how = f"{near_grading.how}; {far} over the distance cap" if far else near_grading.how
    return Grading([i in relevant for i in range(len(docs))], how)


def _distances_to_question(state: RagState, docs: list[RetrievedChunk]) -> list[float]:
    """Cosine distance of each chunk to the question (not to the search query)."""
    question = state["question"]
    if (state.get("query") or question) == question:
        return [doc["distance"] for doc in docs]  # Chroma already measured it against the question
    question_vector, *chunk_vectors = embed([question] + [doc["text"] for doc in docs])
    return [1.0 - float(question_vector @ vector) for vector in chunk_vectors]  # unit vectors: dot product = cosine


# --------------------------------------------------------------------- asking the LLM
def _ask_llm(llm: BaseLLM, question: str, docs: list[RetrievedChunk]) -> Grading:
    """The LLM's verdicts for ``docs``.

    One call grades every chunk; an answer that does not validate, or has not exactly one
    verdict per chunk, falls back to one call per chunk (as does a single chunk).
    """
    how = "1 call per chunk"
    if len(docs) > 1:
        batch = _batch_verdicts(llm, question, docs)
        if len(batch) == len(docs):
            return Grading(batch, "1 batch call")
        how = "batch answer unusable, 1 call per chunk"
    verdicts = [llm.invoke_structured("grade", _grade_message(question, doc), Verdict).yes for doc in docs]
    return Grading(verdicts, how)


def _batch_verdicts(llm: BaseLLM, question: str, docs: list[RetrievedChunk]) -> list[bool]:
    """The verdicts of one ``grade_batch`` call; empty when the answer does not validate."""
    try:
        answer = llm.invoke_structured("grade_batch", _grade_batch_message(question, docs), Verdicts)
    except ValueError as exc:  # pydantic ValidationError and LangChain OutputParserException
        logger.warning("Batch grading answer invalid (%s): grading chunk by chunk", exc)
        return []
    return [verdict == "yes" for verdict in answer.root]


def _grade_message(question: str, doc: RetrievedChunk) -> str:
    return f"Question: {question}\nChunk ({_source(doc)}): {doc['text']}"


def _grade_batch_message(question: str, docs: list[RetrievedChunk]) -> str:
    chunks = [f"Chunk {n} ({_source(doc)}): {doc['text']}" for n, doc in enumerate(docs, 1)]
    # A small model copies the length of any example list, so the count is stated per message.
    count = f"Reply with a JSON list of exactly {len(docs)} verdicts, one per chunk 1-{len(docs)}."
    return "\n\n".join([f"Question: {question}", *chunks, count])


def _source(doc: RetrievedChunk) -> str:
    return f"{doc['metadata']['source']} - {doc['metadata']['section']}"
