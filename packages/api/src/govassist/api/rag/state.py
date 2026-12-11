"""State schemas of the RAG subgraph (independent of the main workflow state)."""
from __future__ import annotations

import operator
from typing import Annotated, Any, Required, TypedDict


class RagInput(TypedDict, total=False):
    """All a caller has to provide: ``question``. ``query`` is optional.

    question  what the chunks must be relevant to: grading always uses it
    query     the first search query, when it differs from the question (the main
              workflow's broadened extra search); default: the question
    """

    question: Required[str]
    query: str


class RagOutput(TypedDict):
    """The subgraph's public result (the contract the main workflow relies on).

    documents            relevant chunks ``[{text, metadata{source, doc_type, title,
                         section}, distance}]``; empty when nothing relevant was found
    rewrites_used        number of query rewrites performed (0..2)
    steps                ``[{name, detail}]`` in execution order, for the UI
    no_relevant_sources  True when no chunk was graded relevant after the last attempt
    """

    documents: list[dict[str, Any]]
    rewrites_used: int
    steps: list[dict[str, str]]
    no_relevant_sources: bool


class RagState(TypedDict, total=False):
    question: str
    query: str
    documents: list[dict[str, Any]]
    graded: list[dict[str, Any]]
    rewrites_used: int
    steps: Annotated[list[dict[str, str]], operator.add]
    no_relevant_sources: bool
    nothing_near: bool  # LLM mode: every chunk was over GRADE_MAX_DISTANCE (no rewrite then)
