"""State schemas of the RAG subgraph (independent of the main workflow state)."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from govassist.core.store import RetrievedChunk


class RagInput(TypedDict):
    """All a caller provides: the ``question`` the chunks must be relevant to (also the first search query)."""

    question: str


class RagStep(TypedDict):
    """One step of the subgraph, in execution order (shown nested under its sub-task)."""

    name: str  # retrieve | grade_documents | rewrite_query
    detail: str


class RagOutput(TypedDict):
    """The subgraph's public result (the contract the main workflow relies on).

    documents            relevant chunks ``[{text, metadata{source, doc_type, title,
                         section}, distance}]``; empty when nothing relevant was found
    rewrites_used        number of query rewrites performed (0..2)
    steps                ``[{name, detail}]`` in execution order, for the UI
    no_relevant_sources  True when no chunk was graded relevant after the last attempt
    """

    documents: list[RetrievedChunk]
    rewrites_used: int
    steps: list[RagStep]
    no_relevant_sources: bool


class RagState(TypedDict, total=False):
    """The subgraph's internal state: its input, output and working keys."""

    question: str
    query: str  # the current search query: the question, then each rewrite
    documents: list[RetrievedChunk]  # the retrieved chunks; after grading, the relevant ones
    rewrites_used: int
    steps: Annotated[list[RagStep], operator.add]
    no_relevant_sources: bool
    nothing_near: bool  # every chunk was over GOVASSIST_GRADE_MAX_DISTANCE (no rewrite then)
