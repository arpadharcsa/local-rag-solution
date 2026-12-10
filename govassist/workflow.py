"""Main LangGraph workflow: decompose -> research -> completeness routing -> compliance -> answer.

::

    decompose -> extract_compliance_params -> research_subtask -> check_completeness
    check_completeness --(a sub-task pending, or empty with a retry left)--> research_subtask
    check_completeness --(all done, compliance params found)--> run_compliance_check
    check_completeness --(all done, no params)--> synthesize_answer
    run_compliance_check -> synthesize_answer -> END

``research_subtask`` calls the separately compiled RAG subgraph
(:data:`govassist.rag.graph.rag_graph`), whose nodes are not part of this graph.

Public API
----------
``run(question) -> dict``      the final :class:`govassist.state.WorkflowState`
``stream(question)``           LangGraph ``stream_mode="updates"`` events, one per node run:
                               ``{node_name: {<state keys the node changed>}}``
``export_mermaid() -> str``    the main graph as a Mermaid diagram (for the README)

State contract (read by the UI, the eval and the load test; keep it stable)
--------------------------------------------------------------------------
``steps``              list of ``{name, detail, status, duration}`` in execution order.
                       ``name`` is the node, ``status`` one of ``done`` | ``retry`` |
                       ``failed`` | ``skipped``, ``duration`` the node's seconds. Every
                       node update in ``stream`` carries the steps it added.
                       ``check_completeness`` emits ``retry`` when a sub-task without
                       sources is searched again and ``failed`` when it stays empty;
                       ``extract_compliance_params`` emits ``skipped`` when the
                       compliance check will not run.
``sources``            de-duplicated cited chunks, in sub-task order, as
                       ``{source, section, doc_type, label}`` with
                       ``label == "<source> – <section>"``; empty when nothing was found.
``timings``            ``stage -> total seconds`` for this run: one entry per node name,
                       ``retrieval`` (RAG searches) and ``llm.<prompt_kind>`` (LLM calls).
                       Every node update carries the totals so far; the last one is final.
``compliance_result``  the compliance tool's output ``{status: pass|fail, results:
                       [{rule_id, passed, explanation, source}]}`` (or its
                       ``invalid_parameter`` error dict); ``{}`` when the check was skipped.

Other keys: ``question``, ``subtasks`` (1-4 strings), ``results`` (sub-task index ->
:class:`govassist.state.SubtaskResult`, the latest search), ``attempts`` (sub-task index
-> searches run, at most 2), ``current`` (index last researched), ``compliance_params``
(``{data_type, hosting_region, model_type}`` or ``{}``), ``answer`` and ``error`` (``None``,
or the message of an LLM failure a node recovered from).
"""
from __future__ import annotations

import functools
import json
import logging
import re
import time
from collections.abc import Callable, Iterator
from typing import Any

from langgraph.graph import END, START, StateGraph

from .compliance.tool import ALLOWED_VALUES, check_compliance
from .llm import MAX_SUBTASKS, get_llm
from .rag.graph import rag_graph
from .state import SourceEntry, StepRecord, SubtaskResult, WorkflowState
from .timing import current_accumulator, timed, use_accumulator

logger = logging.getLogger(__name__)

MAX_ATTEMPTS_PER_SUBTASK = 2  # the first search plus at most one extra search
BROADEN_SUFFIX = "(related governance policies, architecture decisions and runbooks)"
COMPLIANCE_PARAMS = ("data_type", "hosting_region", "model_type")
RECURSION_LIMIT = 50  # worst case: 2 + 4 sub-tasks x 2 searches x 2 nodes + 2 = 20 steps
CHUNK_PROMPT_CHARS = 200


# --------------------------------------------------------------------------- helpers
def _step(name: str, detail: str, status: str = "done") -> dict[str, str]:
    return {"name": name, "detail": detail, "status": status}


def _node(name: str) -> Callable:
    """Time the node under ``name``, stamp its steps' ``duration`` and add ``timings``."""

    def decorator(fn: Callable[[WorkflowState], dict]) -> Callable[[WorkflowState], dict]:
        timed_fn = timed(name)(fn)

        @functools.wraps(fn)
        def wrapper(state: WorkflowState) -> dict:
            start = time.perf_counter()
            update = timed_fn(state)
            duration = round(time.perf_counter() - start, 4)
            update["steps"] = [StepRecord(**s, duration=duration) for s in update.get("steps", [])]
            update["timings"] = current_accumulator().totals()
            return update

        return wrapper

    return decorator


def _json_fragment(text: str, opening: str, closing: str) -> Any:
    """Parse the first ``opening ... closing`` span of ``text`` as JSON (None if impossible)."""
    match = re.search(re.escape(opening) + r".*" + re.escape(closing), text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except ValueError:
        return None


def _parse_subtasks(raw: str) -> list[str] | None:
    items = _json_fragment(raw, "[", "]")
    if not isinstance(items, list) or not all(isinstance(i, str) for i in items):
        return None
    subtasks = [i.strip() for i in items if i.strip()]
    return subtasks[:MAX_SUBTASKS] or None


def _parse_params(raw: str) -> dict[str, str]:
    """All three compliance parameters, normalised and valid, or ``{}``."""
    data = _json_fragment(raw, "{", "}")
    if not isinstance(data, dict):
        return {}
    params = {}
    for name in COMPLIANCE_PARAMS:
        value = data.get(name)
        if not isinstance(value, str):
            return {}
        value = value.strip().lower()
        if value not in ALLOWED_VALUES[name]:
            return {}
        params[name] = value
    return params


def _next_subtask(state: WorkflowState) -> int | None:
    """The lowest sub-task not yet researched, or empty with a search left; else None."""
    results = state.get("results") or {}
    attempts = state.get("attempts") or {}
    for i in range(len(state.get("subtasks") or [])):
        if i not in results:
            return i
        if results[i]["no_relevant_sources"] and attempts.get(i, 0) < MAX_ATTEMPTS_PER_SUBTASK:
            return i
    return None


def _unanswered(state: WorkflowState) -> list[str]:
    results = state.get("results") or {}
    return [s for i, s in enumerate(state.get("subtasks") or []) if not results.get(i, {}).get("documents")]


def _failed_rules(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [r for r in result.get("results", []) if not r["passed"]]


def _cite(rules: list[dict[str, Any]]) -> str:
    return ", ".join(f"{r['rule_id']} ({r['source']})" for r in rules)


def _compliance_line(result: dict[str, Any]) -> str:
    if "error" in result:
        return f"Compliance check: not completed ({result.get('message') or result['error']})"
    failed = _failed_rules(result)
    if failed:
        return f"Compliance check: FAIL. Failed rules: {_cite(failed)}"
    return f"Compliance check: PASS ({len(result.get('results', []))} rules evaluated, none failed)"


def _one_line(text: str, limit: int) -> str:
    return " ".join(text.split())[:limit]


# ----------------------------------------------------------------------------- nodes
@_node("decompose")
def decompose(state: WorkflowState) -> dict:
    question = state["question"]
    error = None
    try:
        subtasks = _parse_subtasks(get_llm().invoke("decompose", question))
    except Exception as exc:  # noqa: BLE001 - any LLM failure falls back to one sub-task
        logger.warning("decompose failed (%s): using the question as the only sub-task", exc)
        error = f"decompose: {exc}"
        subtasks = None
    if subtasks is None:
        subtasks = [question]
        detail = "1 sub-task (the question as asked)"
    else:
        detail = f"{len(subtasks)} sub-task(s): " + " | ".join(subtasks)
    update: dict[str, Any] = {"subtasks": subtasks, "steps": [_step("decompose", detail)]}
    if error:
        update["error"] = error
    return update


@_node("extract_compliance_params")
def extract_compliance_params(state: WorkflowState) -> dict:
    update: dict[str, Any] = {}
    try:
        params = _parse_params(get_llm().invoke("extract_params", state["question"]))
    except Exception as exc:  # noqa: BLE001 - no params means no compliance check
        logger.warning("extract_params failed (%s): compliance check skipped", exc)
        update["error"] = "; ".join(filter(None, [state.get("error"), f"extract_params: {exc}"]))
        params = {}
    if params:
        detail = ", ".join(f"{k}={v}" for k, v in params.items())
        step = _step("extract_compliance_params", detail)
    else:
        step = _step(
            "extract_compliance_params",
            "parameters not determinable from the question: compliance check skipped",
            "skipped",
        )
    update.update(compliance_params=params, steps=[step])
    return update


@_node("research_subtask")
def research_subtask(state: WorkflowState) -> dict:
    i = _next_subtask(state)
    if i is None:  # not reachable through the graph's routing
        return {"steps": [_step("research_subtask", "no sub-task left to research", "skipped")]}
    subtask = state["subtasks"][i]
    attempt = (state.get("attempts") or {}).get(i, 0) + 1
    query = subtask if attempt == 1 else f"{subtask} {BROADEN_SUFFIX}"
    out = rag_graph.invoke({"question": query})
    result = SubtaskResult(
        subtask=subtask,
        query=query,
        documents=out["documents"],
        rewrites_used=out["rewrites_used"],
        no_relevant_sources=out["no_relevant_sources"],
    )
    found = "no relevant sources" if result["no_relevant_sources"] else f"{len(result['documents'])} relevant chunk(s)"
    extra = " (extra search, broadened query)" if attempt > 1 else ""
    detail = f"sub-task {i + 1}/{len(state['subtasks'])}{extra}: {subtask} -> {found}"
    return {
        "current": i,
        "results": {**(state.get("results") or {}), i: result},
        "attempts": {**(state.get("attempts") or {}), i: attempt},
        "steps": [_step("research_subtask", detail)],
    }


@_node("check_completeness")
def check_completeness(state: WorkflowState) -> dict:
    i = state["current"]
    result = state["results"][i]
    attempts = state["attempts"][i]
    done = sum(1 for r in state["results"].values() if not r["no_relevant_sources"])
    total = len(state["subtasks"])
    if not result["no_relevant_sources"]:
        step = _step("check_completeness", f"sub-task {i + 1} complete; {done}/{total} sub-task(s) answered")
    elif attempts < MAX_ATTEMPTS_PER_SUBTASK:
        step = _step("check_completeness", f"sub-task {i + 1} has no relevant sources: searching again", "retry")
    else:
        step = _step(
            "check_completeness",
            f"sub-task {i + 1} still has no relevant sources: it will be reported as unanswered",
            "failed",
        )
    return {"steps": [step]}


def route_after_check(state: WorkflowState) -> str:
    """Conditional edge after ``check_completeness``."""
    if _next_subtask(state) is not None:
        return "research_subtask"
    if state.get("compliance_params"):
        return "run_compliance_check"
    return "synthesize_answer"


@_node("run_compliance_check")
def run_compliance_check(state: WorkflowState) -> dict:
    result = check_compliance.invoke(dict(state["compliance_params"]))
    if "error" in result:
        step = _step("run_compliance_check", _compliance_line(result), "failed")
    else:
        failed = _failed_rules(result)
        detail = f"{result['status'].upper()}: {len(result['results'])} rule(s) evaluated"
        detail += f"; failed: {_cite(failed)}" if failed else "; none failed"
        step = _step("run_compliance_check", detail)
    return {"compliance_result": result, "steps": [step]}


def _build_sources(state: WorkflowState) -> list[SourceEntry]:
    seen: dict[tuple[str, str], SourceEntry] = {}
    results = state.get("results") or {}
    for i in sorted(results):
        for doc in results[i]["documents"]:
            meta = doc["metadata"]
            key = (meta["source"], meta["section"])
            if key not in seen:
                seen[key] = SourceEntry(
                    source=meta["source"],
                    section=meta["section"],
                    doc_type=meta["doc_type"],
                    label=f"{meta['source']} – {meta['section']}",
                )
    return list(seen.values())


def _answer_prompt(state: WorkflowState, gaps: list[str]) -> str:
    """Prompt in the format the dummy LLM echoes (``- `` bullets, ``Compliance``, ``Could not answer``)."""
    lines = [f"Question: {state['question']}", ""]
    seen: set[tuple[str, str, str]] = set()
    results = state.get("results") or {}
    for i, subtask in enumerate(state["subtasks"]):
        lines.append(f"Sub-task {i + 1}: {subtask}")
        for doc in results.get(i, {}).get("documents", []):
            meta = doc["metadata"]
            text = _one_line(doc["text"], CHUNK_PROMPT_CHARS)
            key = (meta["source"], meta["section"], text)
            if key not in seen:
                seen.add(key)
                lines.append(f"- [{meta['source']} – {meta['section']}] {text}")
    lines.append("")
    lines += [f"Could not answer: {gap} (no relevant sources found)" for gap in gaps]
    if state.get("compliance_result"):
        lines.append(_compliance_line(state["compliance_result"]))
    return "\n".join(lines)


@_node("synthesize_answer")
def synthesize_answer(state: WorkflowState) -> dict:
    gaps = _unanswered(state)
    answer = get_llm().invoke("answer", _answer_prompt(state, gaps)).strip()
    # The answer must name every gap and every failed rule, whatever the model wrote.
    missing = [f"Could not answer: {gap} (no relevant sources found)" for gap in gaps if gap not in answer]
    compliance = state.get("compliance_result") or {}
    if compliance and any(r["rule_id"] not in answer for r in _failed_rules(compliance)):
        missing.append(_compliance_line(compliance))
    if missing:
        answer = "\n".join(filter(None, [answer, *missing]))
    sources = _build_sources(state)
    detail = f"answer from {len(sources)} source(s)"
    if gaps:
        detail += f"; {len(gaps)} sub-task(s) could not be answered"
    return {"answer": answer, "sources": sources, "steps": [_step("synthesize_answer", detail)]}


# ----------------------------------------------------------------------------- graph
def build_workflow():
    graph = StateGraph(WorkflowState)
    graph.add_node("decompose", decompose)
    graph.add_node("extract_compliance_params", extract_compliance_params)
    graph.add_node("research_subtask", research_subtask)
    graph.add_node("check_completeness", check_completeness)
    graph.add_node("run_compliance_check", run_compliance_check)
    graph.add_node("synthesize_answer", synthesize_answer)
    graph.add_edge(START, "decompose")
    graph.add_edge("decompose", "extract_compliance_params")
    graph.add_edge("extract_compliance_params", "research_subtask")
    graph.add_edge("research_subtask", "check_completeness")
    graph.add_conditional_edges(
        "check_completeness",
        route_after_check,
        {
            "research_subtask": "research_subtask",
            "run_compliance_check": "run_compliance_check",
            "synthesize_answer": "synthesize_answer",
        },
    )
    graph.add_edge("run_compliance_check", "synthesize_answer")
    graph.add_edge("synthesize_answer", END)
    return graph.compile()


workflow_graph = build_workflow()


def initial_state(question: str) -> WorkflowState:
    return WorkflowState(
        question=question,
        subtasks=[],
        results={},
        attempts={},
        current=0,
        compliance_params={},
        compliance_result={},
        answer="",
        sources=[],
        steps=[],
        timings={},
        error=None,
    )


def _run_config() -> dict[str, Any]:
    return {"recursion_limit": RECURSION_LIMIT}


def run(question: str) -> dict[str, Any]:
    """Run the workflow on one question and return the final state."""
    with use_accumulator():
        return workflow_graph.invoke(initial_state(question), config=_run_config())


def stream(question: str) -> Iterator[dict[str, Any]]:
    """Yield ``{node_name: update}`` after each node, as LangGraph ``stream_mode="updates"``."""
    with use_accumulator():
        yield from workflow_graph.stream(initial_state(question), config=_run_config(), stream_mode="updates")


def export_mermaid() -> str:
    """The main graph as Mermaid source (RAG subgraph nodes are not part of it)."""
    return workflow_graph.get_graph().draw_mermaid()
