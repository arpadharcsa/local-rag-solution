"""State schema of the main workflow (see :mod:`govassist.workflow` for the contract)."""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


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
    documents: list[dict[str, Any]]
    rewrites_used: int
    no_relevant_sources: bool


class WorkflowState(TypedDict, total=False):
    question: str
    subtasks: list[str]
    results: dict[int, SubtaskResult]
    attempts: dict[int, int]
    current: int
    compliance_params: dict[str, str]
    compliance_result: dict[str, Any]
    answer: str
    sources: list[SourceEntry]
    steps: Annotated[list[StepRecord], operator.add]
    timings: dict[str, float]
    error: str | None
