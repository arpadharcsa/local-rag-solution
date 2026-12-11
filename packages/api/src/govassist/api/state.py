"""State schema of the main workflow (see :mod:`govassist.api.workflow` for the contract)."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict, TypeVar

from govassist.core.store import RetrievedChunk

from .rag.state import RagStep

K = TypeVar("K")
V = TypeVar("V")
Number = TypeVar("Number", int, float)


class StepRecord(TypedDict):
    """One row of the steps log the UI renders."""

    name: str  # the node that produced it
    detail: str  # one human-readable line
    status: str  # done | retry | failed | skipped
    duration: float  # seconds the node took


class SourceEntry(TypedDict):
    """One de-duplicated cited source."""

    source: str  # KB file name
    section: str
    doc_type: str  # adr | runbook | policy
    label: str  # "<source> – <section>"


class SubtaskResult(TypedDict):
    """The latest RAG subgraph result for one sub-task."""

    subtask: str
    query: str  # the question sent to the RAG subgraph (broadened on a retry)
    documents: list[RetrievedChunk]
    rewrites_used: int
    no_relevant_sources: bool
    rag_steps: list[RagStep]  # the RAG subgraph's own steps (retrieve, grade, rewrite), in order


class RuleEvidence(RetrievedChunk):
    """A chunk from a document an evaluated compliance rule comes from."""

    rule_ids: list[str]  # the evaluated rules that cite this document


def merge_dicts(left: dict[K, V] | None, right: dict[K, V] | None) -> dict[K, V]:
    """Reducer: parallel research branches each add their own sub-task's entry."""
    return {**(left or {}), **(right or {})}


def merge_totals(left: dict[str, Number] | None, right: dict[str, Number] | None) -> dict[str, Number]:
    """Reducer for ``timings`` / ``call_counts``: the per-key maximum.

    Every node writes the run's running totals, which only grow, so the maximum is the
    latest total.
    """
    merged = dict(left or {})
    for key, value in (right or {}).items():
        merged[key] = max(merged.get(key, value), value)
    return merged


class ResearchTask(TypedDict):
    """What one parallel ``research_subtask`` branch receives (a LangGraph ``Send``)."""

    index: int  # position of the sub-task in ``subtasks``
    subtask: str
    attempt: int  # 1 = first search, 2 = the broadened extra search


class WorkflowState(TypedDict, total=False):
    """The main workflow's state (contract in :mod:`govassist.api.workflow`)."""

    question: str
    subtasks: list[str]
    results: Annotated[dict[int, SubtaskResult], merge_dicts]
    attempts: Annotated[dict[int, int], merge_dicts]
    compliance_params: dict[str, str]
    compliance_result: dict[str, Any]
    rule_evidence: list[RuleEvidence]  # chunks from the documents behind the evaluated rules
    answer: str
    answer_attempts: int  # drafts written by synthesize_answer (at most 2)
    answer_feedback: str | None  # why verify_answer rejected the last draft
    verification: dict[str, Any]  # verify_answer's result, see govassist.api.workflow
    sources: list[SourceEntry]
    steps: Annotated[list[StepRecord], operator.add]
    timings: Annotated[dict[str, float], merge_totals]
    call_counts: Annotated[dict[str, int], merge_totals]
    error: str | None
