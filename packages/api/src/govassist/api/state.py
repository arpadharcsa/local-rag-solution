"""State schema of the main workflow (the contract is :class:`WorkflowState`)."""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict, TypeVar

from govassist.core.store import RetrievedChunk

from .rag.state import RagStep
from .tools.compliance.check import ComplianceResult

K = TypeVar("K")
V = TypeVar("V")

StepStatus = Literal["done", "retry", "failed", "skipped"]


class StepRecord(TypedDict):
    """One row of the steps log the UI renders."""

    name: str  # the node that produced it
    detail: str  # one human-readable line
    status: StepStatus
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


class ResearchTask(TypedDict):
    """What one parallel ``research_subtask`` branch receives (a LangGraph ``Send``)."""

    index: int  # position of the sub-task in ``subtasks``
    subtask: str


class WorkflowState(TypedDict, total=False):
    """The main workflow's state.

    This is a contract: the UI, the evaluation and the load test read it, so keep it stable.
    """

    question: str
    subtasks: list[str]  # 1-4 strings
    results: Annotated[dict[int, SubtaskResult], merge_dicts]  # by sub-task index

    # The sub-tasks without relevant sources (written by check_completeness); the answer names each one.
    unanswered: list[str]

    # The arguments of the LLM's compliance tool call: {data_type, hosting_region, model_type, scenario},
    # or {} when the check is skipped.
    # scenario is planned_solution unless the question describes an incident.
    compliance_params: dict[str, str]
    compliance_result: ComplianceResult | None  # None when the check was skipped
    # Chunks from the documents behind the evaluated rules; [] when the check did not run.
    rule_evidence: list[RuleEvidence]

    answer: str  # ends with workflow.UNVERIFIED_NOTE when verify_answer rejected the rewrite too
    answer_attempts: int  # drafts written by synthesize_answer (at most 2)
    answer_feedback: str | None  # why verify_answer rejected the last draft; None when it did not
    # The cited chunks without duplicates, in sub-task order; empty when nothing was found.
    sources: list[SourceEntry]

    # In execution order; every node update in workflow.stream() carries the steps it added.
    # check_completeness emits "failed" for a sub-task without relevant sources;
    # request_compliance_check emits "skipped" when the compliance check will not run.
    steps: Annotated[list[StepRecord], operator.add]
