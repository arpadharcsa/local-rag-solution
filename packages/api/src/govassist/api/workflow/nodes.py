"""The main workflow's nodes and conditional edges (wired together in :mod:`.graph`).

Every node is a function of the state that returns its update. The :func:`_node`
decorator gives each update the bookkeeping the state contract promises: the node's
steps with their name and duration, and the run's ``timings`` / ``call_counts`` so far.
"""

from __future__ import annotations

import functools
import logging
import re
import time
from collections.abc import Callable
from typing import Any, ParamSpec

from langgraph.errors import GraphBubbleUp
from langgraph.graph import END
from langgraph.types import Send

from govassist.core import config
from govassist.core.store import RetrievedChunk, search
from govassist.core.timing import current_accumulator, record, timed

from ..compliance.tool import check_compliance
from ..llm import Verdict, get_llm
from ..rag.graph import rag_graph
from ..state import ResearchTask, RuleEvidence, StepRecord, SubtaskResult, WorkflowState
from .answer import (
    NO_SOURCES_ANSWER,
    REWRITE_INSTRUCTION,
    UNVERIFIED_NOTE,
    answer_prompt,
    build_sources,
    cite_rules,
    compliance_line,
    evidence_docs,
    failed_rules,
    gap_line,
    judge_prompt,
    with_required_lines,
)
from .parsing import ComplianceParams, Subtasks, clean_subtasks, complete_params, unstated_params

logger = logging.getLogger(__name__)

MAX_ATTEMPTS_PER_SUBTASK = 2  # the first search plus at most one extra search
MAX_ANSWER_DRAFTS = 2  # the first answer plus at most one rewrite after verify_answer
EVIDENCE_CHUNKS_PER_DOCUMENT = 1
BROADEN_SUFFIX = "(related governance policies, architecture decisions and runbooks)"
ONE_SUBTASK = "1 sub-task (the question as asked)"
PARAMS_NOT_DETERMINABLE = "parameters not determinable from the question: compliance check skipped"
_CITED_FILE = re.compile(r"[\w.-]+\.(?:md|markdown|txt|pdf)\b")

P = ParamSpec("P")  # a node takes the state, or its Send payload
NodeFn = Callable[P, dict[str, Any]]


class NodeFailedError(RuntimeError):
    """A workflow node raised: ``node`` is its name, ``cause`` what it raised."""

    def __init__(self, node: str, cause: Exception) -> None:
        """Wrap ``cause``; the message is ``"<cause type>: <cause>"``."""
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.node = node
        self.cause = cause


# --------------------------------------------------------------------------- helpers
def _node(name: str) -> Callable[[NodeFn[P]], NodeFn[P]]:
    """Make the decorated function the workflow node ``name``.

    The wrapper times the node, gives its steps their ``name`` and ``duration``, adds the
    run's ``timings`` and ``call_counts`` so far, and re-raises a failure as
    :class:`NodeFailedError` so callers know which node failed.
    """

    def decorator(fn: NodeFn[P]) -> NodeFn[P]:
        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> dict[str, Any]:
            start = time.perf_counter()
            try:
                update = fn(*args, **kwargs)
            except GraphBubbleUp:  # LangGraph's own control flow, not a failure
                raise
            except Exception as exc:
                raise NodeFailedError(name, exc) from exc
            finally:
                duration = time.perf_counter() - start
                record(name, duration)
            update["steps"] = [
                StepRecord(name=name, detail=step["detail"], status=step["status"], duration=round(duration, 4))
                for step in update.get("steps", [])
            ]
            accumulator = current_accumulator()
            update["timings"] = accumulator.totals()
            update["call_counts"] = {stage: len(durations) for stage, durations in accumulator.calls().items()}
            return update

        return wrapper

    return decorator


def _step(detail: str, status: str = "done") -> dict[str, str]:
    """One step of the running node (``status``: done | retry | failed | skipped)."""
    return {"detail": detail, "status": status}


def _max_attempts() -> int:
    return MAX_ATTEMPTS_PER_SUBTASK if config.get_settings().extra_search else 1


def _to_research(state: WorkflowState) -> list[ResearchTask]:
    """Every sub-task not researched yet, or empty with a search left, as a research task."""
    results = state.get("results") or {}
    attempts = state.get("attempts") or {}
    tasks = []
    for i, subtask in enumerate(state.get("subtasks") or []):
        searched = attempts.get(i, 0)
        if i not in results or (results[i]["no_relevant_sources"] and searched < _max_attempts()):
            tasks.append(ResearchTask(index=i, subtask=subtask, attempt=searched + 1))
    return tasks


def _unanswered(state: WorkflowState) -> list[str]:
    results = state.get("results") or {}
    subtasks = state.get("subtasks") or []
    return [subtask for i, subtask in enumerate(subtasks) if i not in results or not results[i]["documents"]]


# ------------------------------------------------------------------------------ nodes
@_node("decompose")
def decompose(state: WorkflowState) -> dict[str, Any]:
    """Split the question into 1-4 sub-tasks (the question itself when that fails)."""
    question = state["question"]
    if not config.get_settings().decompose:  # ablation: plain RAG on the question as asked
        return {"subtasks": [question], "steps": [_step("decomposition off: 1 sub-task (the question as asked)")]}
    try:
        subtasks = clean_subtasks(get_llm().invoke_structured("decompose", question, Subtasks))
    except Exception as exc:  # noqa: BLE001 - any LLM failure falls back to one sub-task
        logger.warning("decompose failed (%s): using the question as the only sub-task", exc)
        return {"subtasks": [question], "error": f"decompose: {exc}", "steps": [_step(ONE_SUBTASK)]}
    if subtasks is None:
        return {"subtasks": [question], "steps": [_step(ONE_SUBTASK)]}
    detail = f"{len(subtasks)} sub-task(s): " + " | ".join(subtasks)
    return {"subtasks": subtasks, "steps": [_step(detail)]}


@_node("extract_compliance_params")
def extract_compliance_params(state: WorkflowState) -> dict[str, Any]:
    """The question's compliance parameters; ``{}`` (check skipped) unless it states all three."""
    question = state["question"]
    try:
        params = complete_params(get_llm().invoke_structured("extract_params", question, ComplianceParams))
    except Exception as exc:  # noqa: BLE001 - no params means no compliance check
        logger.warning("extract_params failed (%s): compliance check skipped", exc)
        error = "; ".join(filter(None, [state.get("error"), f"extract_params: {exc}"]))
        return {"compliance_params": {}, "error": error, "steps": [_step(PARAMS_NOT_DETERMINABLE, "skipped")]}
    if not params:
        return {"compliance_params": {}, "steps": [_step(PARAMS_NOT_DETERMINABLE, "skipped")]}
    unstated = unstated_params(question)
    if unstated:
        detail = f"{', '.join(unstated)} not stated in the question: compliance check skipped"
        return {"compliance_params": {}, "steps": [_step(detail, "skipped")]}
    detail = ", ".join(f"{name}={value}" for name, value in params.items())
    return {"compliance_params": params, "steps": [_step(detail)]}


@_node("research_subtask")
def research_subtask(state: ResearchTask) -> dict[str, Any]:
    """One parallel branch: research one sub-task.

    LangGraph hands the branch its ``Send`` payload as its state, not the workflow state.
    """
    i, subtask, attempt = state["index"], state["subtask"], state["attempt"]
    query = subtask if attempt == 1 else f"{subtask} {BROADEN_SUFFIX}"
    # The broadened text is only the search query: relevance is still graded against the sub-task.
    out = rag_graph.invoke({"question": subtask, "query": query})
    result = SubtaskResult(
        subtask=subtask,
        query=query,
        documents=out["documents"],
        rewrites_used=out["rewrites_used"],
        no_relevant_sources=out["no_relevant_sources"],
        rag_steps=list(out.get("steps") or []),
    )
    found = "no relevant sources" if result["no_relevant_sources"] else f"{len(result['documents'])} relevant chunk(s)"
    extra = " (extra search, broadened query)" if attempt > 1 else ""
    detail = f"sub-task {i + 1}{extra}: {subtask} -> {found}"
    return {"results": {i: result}, "attempts": {i: attempt}, "steps": [_step(detail)]}


@_node("check_completeness")
def check_completeness(state: WorkflowState) -> dict[str, Any]:
    """Join of the parallel branches: one step per sub-task researched in this round."""
    results, attempts = state["results"], state["attempts"]
    latest_round = max(attempts.values())  # round 1 = every sub-task; round 2 = the extra searches
    answered = sum(1 for result in results.values() if not result["no_relevant_sources"])
    total = len(state["subtasks"])
    steps = []
    for i in sorted(i for i, searched in attempts.items() if searched == latest_round):
        if not results[i]["no_relevant_sources"]:
            steps.append(_step(f"sub-task {i + 1} complete; {answered}/{total} sub-task(s) answered"))
        elif attempts[i] < _max_attempts():
            steps.append(_step(f"sub-task {i + 1} has no relevant sources: searching again", "retry"))
        else:
            detail = f"sub-task {i + 1} still has no relevant sources: it will be reported as unanswered"
            steps.append(_step(detail, "failed"))
    return {"steps": steps}


@_node("run_compliance_check")
def run_compliance_check(state: WorkflowState) -> dict[str, Any]:
    """Run the deterministic compliance tool on the extracted parameters."""
    result = check_compliance.invoke(dict(state["compliance_params"]))
    if "error" in result:
        return {"compliance_result": result, "steps": [_step(compliance_line(result), "failed")]}
    failed = failed_rules(result)
    detail = f"{result['status'].upper()}: {len(result['results'])} rule(s) evaluated"
    detail += f"; failed: {cite_rules(failed)}" if failed else "; none failed"
    return {"compliance_result": result, "steps": [_step(detail)]}


@timed("retrieval")
def _evidence_search(query: str, source: str) -> list[RetrievedChunk]:
    return search(query, k=EVIDENCE_CHUNKS_PER_DOCUMENT, where={"source": source})


@_node("collect_rule_evidence")
def collect_rule_evidence(state: WorkflowState) -> dict[str, Any]:
    """Search each document an evaluated rule comes from, with those rules' explanations."""
    result = state.get("compliance_result") or {}
    if not config.get_settings().rule_evidence:  # ablation
        return {"rule_evidence": [], "steps": [_step("rule evidence off", "skipped")]}
    if "error" in result or not result.get("results"):
        return {"rule_evidence": [], "steps": [_step("no evaluated rules: nothing to collect", "skipped")]}
    rules_by_source: dict[str, list[dict[str, Any]]] = {}
    for rule in result["results"]:
        rules_by_source.setdefault(rule["source"], []).append(rule)
    evidence: list[RuleEvidence] = []
    for source, rules in rules_by_source.items():
        query = " ".join(rule["explanation"] for rule in rules)
        rule_ids = [rule["rule_id"] for rule in rules]
        evidence += [
            RuleEvidence(text=doc["text"], metadata=doc["metadata"], distance=doc["distance"], rule_ids=rule_ids)
            for doc in _evidence_search(query, source)
        ]
    detail = (
        f"{len(evidence)} chunk(s) from {len(rules_by_source)} document(s) behind "
        f"{len(result['results'])} evaluated rule(s)"
    )
    return {"rule_evidence": evidence, "steps": [_step(detail)]}


@_node("synthesize_answer")
def synthesize_answer(state: WorkflowState) -> dict[str, Any]:
    """Write the answer from the retrieved chunks, naming every gap and every failed rule."""
    gaps = _unanswered(state)
    drafts = (state.get("answer_attempts") or 0) + 1
    if not evidence_docs(state) and not state.get("compliance_result"):
        # Nothing to answer from: a fixed abstention. Asked anyway, a small model answers
        # from its own knowledge and invents a source file (seen with llama3.2:3b).
        answer = "\n".join([NO_SOURCES_ANSWER, *(gap_line(gap) for gap in gaps)])
        detail = f"no relevant sources: {len(gaps)} sub-task(s) could not be answered (no LLM call)"
        return {"answer": answer, "sources": [], "answer_attempts": drafts, "steps": [_step(detail)]}
    prompt = answer_prompt(state, gaps)
    feedback = state.get("answer_feedback")
    if feedback:  # verify_answer rejected the previous draft
        prompt += REWRITE_INSTRUCTION.format(feedback=feedback)
    answer = with_required_lines(get_llm().invoke("answer", prompt).strip(), gaps, state.get("compliance_result") or {})
    sources = build_sources(state)
    detail = f"answer from {len(sources)} source(s)"
    if gaps:
        detail += f"; {len(gaps)} sub-task(s) could not be answered"
    if drafts > 1:
        detail += " (rewritten after verification)"
    return {"answer": answer, "sources": sources, "answer_attempts": drafts, "steps": [_step(detail)]}


@_node("verify_answer")
def verify_answer(state: WorkflowState) -> dict[str, Any]:
    """Check the draft against its sources: cited files must be sources, claims supported."""
    if not config.get_settings().verify_answer:
        return {"verification": {"checked": False}, "steps": [_step("answer verification off", "skipped")]}
    drafts = state.get("answer_attempts") or 1
    answer = state.get("answer") or ""
    docs = evidence_docs(state)
    source_files = {doc["metadata"]["source"] for doc in docs}
    unsupported = sorted(set(_CITED_FILE.findall(answer)) - source_files)
    judge = _judge_verdict(state["question"], answer, docs)
    faithful = not unsupported and judge != "no"
    verification = {
        "checked": True,
        "faithful": faithful,
        "judge": judge,
        "unsupported_citations": unsupported,
        "drafts": drafts,
    }
    if faithful:
        detail = f"supported by {len(source_files)} source file(s) (judge: {judge})"
        return {"verification": verification, "answer_feedback": None, "steps": [_step(detail)]}
    feedback = _rejection_reasons(unsupported, judge)
    if drafts < MAX_ANSWER_DRAFTS:
        step = _step(f"not supported: {feedback}; rewriting once", "retry")
        return {"verification": verification, "answer_feedback": feedback, "steps": [step]}
    step = _step(f"still not supported after a rewrite ({feedback}): answer flagged", "failed")
    return {"verification": verification, "answer": f"{answer}\n\n{UNVERIFIED_NOTE}", "steps": [step]}


def _judge_verdict(question: str, answer: str, docs: list[Any]) -> str:
    """``yes`` | ``no`` from the LLM judge, or why it was not asked (``not needed`` | ``off`` | ``error``)."""
    if not docs:  # nothing retrieved: the answer can only say it could not answer
        return "not needed"
    if not config.get_settings().verify_judge:
        return "off"
    try:
        return get_llm().invoke_structured("judge", judge_prompt(question, answer, docs), Verdict).root
    except Exception as exc:  # noqa: BLE001 - an unavailable judge must not fail the answer
        logger.warning("verify_answer: judge failed (%s): checking citations only", exc)
        return "error"


def _rejection_reasons(unsupported: list[str], judge: str) -> str:
    reasons = []
    if unsupported:
        reasons.append(f"it cites {', '.join(unsupported)}, which no search returned")
    if judge == "no":
        reasons.append("the judge found statements the sources do not support")
    return " and ".join(reasons)


# ------------------------------------------------------------------- conditional edges
def research_sends(state: WorkflowState) -> list[Send]:
    """One parallel ``research_subtask`` branch per sub-task that still needs a search."""
    return [Send("research_subtask", task) for task in _to_research(state)]


def route_after_check(state: WorkflowState) -> list[Send] | str:
    """After ``check_completeness``: extra searches in parallel, else onwards."""
    sends = research_sends(state)
    if sends:
        return sends
    if state.get("compliance_params"):
        return "run_compliance_check"
    return "synthesize_answer"


def route_after_verify(state: WorkflowState) -> str:
    """After ``verify_answer``: one rewrite of an unsupported answer, else the end."""
    if state.get("answer_feedback") and (state.get("answer_attempts") or 1) < MAX_ANSWER_DRAFTS:
        return "synthesize_answer"
    return END
