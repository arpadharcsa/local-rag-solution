"""Main LangGraph workflow: decompose -> parallel research -> completeness routing -> compliance -> answer.

::

    decompose -> extract_compliance_params ==Send per sub-task==> research_subtask (parallel)
    research_subtask -> check_completeness                          (joins the branches)
    check_completeness ==Send per empty sub-task with a retry left==> research_subtask
    check_completeness --(all done, compliance params found)--> run_compliance_check
    check_completeness --(all done, no params)--> synthesize_answer
    run_compliance_check -> collect_rule_evidence -> synthesize_answer
    synthesize_answer -> verify_answer
    verify_answer --(unsupported, one rewrite left)--> synthesize_answer
    verify_answer --(supported, or rewritten once already)--> END

The sub-tasks are independent, so they are researched in parallel (map-reduce with
LangGraph ``Send``): the latency of a question is that of its slowest sub-task, not the
sum. ``research_subtask`` calls the separately compiled RAG subgraph
(:data:`govassist.api.rag.graph.rag_graph`), whose nodes are not part of this graph.

``collect_rule_evidence`` chains the compliance tool to retrieval: for every document an
evaluated rule comes from, it searches that document only (metadata filter) with the
rules' explanations, so the answer quotes and cites the policy text behind the verdict
even when the question's wording never retrieved it.

Public API
----------
``run(question) -> dict``      the final :class:`govassist.api.state.WorkflowState`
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
``call_counts``        ``stage -> number of calls`` for this run, same keys as ``timings``
                       (e.g. ``llm.grade_batch`` = LLM gradings, ``retrieval`` = searches).
                       Node times of parallel branches add up, so ``research_subtask`` can
                       exceed the wall-clock time of the run.
``compliance_result``  the compliance tool's output ``{status: pass|fail, results:
                       [{rule_id, passed, explanation, source}]}`` (or its
                       ``invalid_parameter`` error dict); ``{}`` when the check was skipped.
``rule_evidence``      chunks (``{text, metadata, distance, rule_ids}``) from the documents
                       behind the evaluated rules; ``[]`` when the check did not run.
``verification``       ``verify_answer``'s result: ``{checked, faithful, judge (yes|no|
                       not needed), unsupported_citations, drafts}``. An answer still
                       unsupported after one rewrite ends with :data:`UNVERIFIED_NOTE`.

Other keys: ``question``, ``subtasks`` (1-4 strings), ``results`` (sub-task index ->
:class:`govassist.api.state.SubtaskResult`, the latest search), ``attempts`` (sub-task index
-> searches run, at most 2), ``compliance_params``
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
from langgraph.types import Send

from govassist.core import config
from govassist.core.store import search
from govassist.core.timing import current_accumulator, timed, use_accumulator

from .compliance.tool import ALLOWED_VALUES, check_compliance
from .llm import MAX_SUBTASKS, get_llm
from .rag.graph import rag_graph
from .state import ResearchTask, SourceEntry, StepRecord, SubtaskResult, WorkflowState

logger = logging.getLogger(__name__)

MAX_ATTEMPTS_PER_SUBTASK = 2  # the first search plus at most one extra search
BROADEN_SUFFIX = "(related governance policies, architecture decisions and runbooks)"
COMPLIANCE_PARAMS = ("data_type", "hosting_region", "model_type")
RECURSION_LIMIT = 25  # worst case: decompose, extract, 2 x (research, check), compliance, evidence,
#                       2 x (answer, verify) = 11 steps
CHUNK_PROMPT_CHARS = 500  # 200 left llama3.2:3b filling gaps from its own knowledge
JUDGE_CHUNK_CHARS = 500
MAX_ANSWER_DRAFTS = 2  # the first answer plus at most one rewrite after verify_answer
NO_SOURCES_ANSWER = "No relevant sources were found in the knowledge base, so this question could not be answered."
UNVERIFIED_NOTE = "Note: an automatic check could not confirm every statement above against the cited sources."
_CITED_FILE = re.compile(r"[\w.-]+\.(?:md|markdown|txt|pdf)\b")
EVIDENCE_CHUNKS_PER_DOCUMENT = 1


# --------------------------------------------------------------------------- helpers
def _step(name: str, detail: str, status: str = "done") -> dict[str, str]:
    return {"name": name, "detail": detail, "status": status}


def _node(name: str) -> Callable:
    """Time the node under ``name``, stamp its steps' ``duration`` and add ``timings``."""

    def decorator(fn: Callable[[WorkflowState], dict]) -> Callable[[WorkflowState], dict]:
        timed_fn = timed(name)(fn)

        @functools.wraps(fn)
        def wrapper(state: Any) -> dict:
            start = time.perf_counter()
            update = timed_fn(state)
            duration = round(time.perf_counter() - start, 4)
            update["steps"] = [
                StepRecord(name=s["name"], detail=s["detail"], status=s["status"], duration=duration)
                for s in update.get("steps", [])
            ]
            acc = current_accumulator()
            update["timings"] = acc.totals()
            update["call_counts"] = {stage: len(d) for stage, d in acc.calls().items()}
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


# A compliance parameter counts only when the question states it. llama3.2:3b filled in all
# three (public, eu-west, third_party_api) for "How do I configure a Kubernetes horizontal
# pod autoscaler?", and the tool then judged a plan nobody described.
_PARAM_CUES = {
    "data_type": re.compile(r"\bdata\b|\bpii\b|personal|customer", re.I),
    "hosting_region": re.compile(
        r"\bregions?\b|\beu\b|non[- ]eu|\bus\b|\b(?:us|eu|ap)[- ](?:east|west|central|south)\b|europe|"
        r"\basia\b|\bindia\b|united states|america|\bhost(?:s|ed|ing)? (?:it )?in\b", re.I),
    "model_type": re.compile(r"\bmodels?\b|\bllms?\b|\bapis?\b|self[- ]hosted|third[- ]party|openai|on[- ]prem", re.I),
}


def _unstated_params(question: str) -> list[str]:
    return [name for name, cue in _PARAM_CUES.items() if not cue.search(question)]


def _max_attempts() -> int:
    return MAX_ATTEMPTS_PER_SUBTASK if config.extra_search_enabled() else 1


def _to_research(state: WorkflowState) -> list[ResearchTask]:
    """Every sub-task not researched yet, or empty with a search left, as a research task."""
    results = state.get("results") or {}
    attempts = state.get("attempts") or {}
    limit = _max_attempts()
    tasks = []
    for i, subtask in enumerate(state.get("subtasks") or []):
        if i not in results or (results[i]["no_relevant_sources"] and attempts.get(i, 0) < limit):
            tasks.append(ResearchTask(index=i, subtask=subtask, attempt=attempts.get(i, 0) + 1))
    return tasks


def _sends(state: WorkflowState) -> list[Send]:
    return [Send("research_subtask", task) for task in _to_research(state)]


def _unanswered(state: WorkflowState) -> list[str]:
    results = state.get("results") or {}
    return [s for i, s in enumerate(state.get("subtasks") or []) if i not in results or not results[i]["documents"]]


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
    if not config.decompose_enabled():  # ablation: plain RAG on the question as asked
        step = _step("decompose", "decomposition off: 1 sub-task (the question as asked)")
        return {"subtasks": [question], "steps": [step]}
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
    unstated = _unstated_params(state["question"]) if params else []
    if unstated:
        detail = f"{', '.join(unstated)} not stated in the question: compliance check skipped"
        step = _step("extract_compliance_params", detail, "skipped")
        params = {}
    elif params:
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
def research_subtask(task: ResearchTask) -> dict:
    """One parallel branch: research one sub-task (its own ``Send`` payload, not the state)."""
    i, subtask, attempt = task["index"], task["subtask"], task["attempt"]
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
    return {"results": {i: result}, "attempts": {i: attempt}, "steps": [_step("research_subtask", detail)]}


@_node("check_completeness")
def check_completeness(state: WorkflowState) -> dict:
    """Join of the parallel branches: one step per sub-task researched in this round."""
    results, attempts = state["results"], state["attempts"]
    latest = max(attempts.values())  # round 1 = every sub-task; round 2 = the extra searches
    done = sum(1 for r in results.values() if not r["no_relevant_sources"])
    total = len(state["subtasks"])
    steps = []
    for i in sorted(i for i, n in attempts.items() if n == latest):
        if not results[i]["no_relevant_sources"]:
            steps.append(_step("check_completeness", f"sub-task {i + 1} complete; {done}/{total} sub-task(s) answered"))
        elif attempts[i] < _max_attempts():
            steps.append(_step("check_completeness",
                               f"sub-task {i + 1} has no relevant sources: searching again", "retry"))
        else:
            steps.append(_step("check_completeness",
                               f"sub-task {i + 1} still has no relevant sources: it will be reported as unanswered",
                               "failed"))
    return {"steps": steps}


def route_after_check(state: WorkflowState) -> list[Send] | str:
    """Conditional edge after ``check_completeness``: extra searches in parallel, else onwards."""
    sends = _sends(state)
    if sends:
        return sends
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


@timed("retrieval")
def _evidence_search(query: str, source: str) -> list[dict[str, Any]]:
    return search(query, k=EVIDENCE_CHUNKS_PER_DOCUMENT, where={"source": source})


@_node("collect_rule_evidence")
def collect_rule_evidence(state: WorkflowState) -> dict:
    """Search each document an evaluated rule comes from, with those rules' explanations."""
    result = state.get("compliance_result") or {}
    if not config.rule_evidence_enabled():  # ablation
        return {"rule_evidence": [], "steps": [_step("collect_rule_evidence", "rule evidence off", "skipped")]}
    if "error" in result or not result.get("results"):
        step = _step("collect_rule_evidence", "no evaluated rules: nothing to collect", "skipped")
        return {"rule_evidence": [], "steps": [step]}
    by_source: dict[str, list[dict[str, Any]]] = {}
    for rule in result["results"]:
        by_source.setdefault(rule["source"], []).append(rule)
    evidence = []
    for source, rules in by_source.items():
        query = " ".join(r["explanation"] for r in rules)
        for doc in _evidence_search(query, source):
            evidence.append({**doc, "rule_ids": [r["rule_id"] for r in rules]})
    detail = (f"{len(evidence)} chunk(s) from {len(by_source)} document(s) behind "
              f"{len(result['results'])} evaluated rule(s)")
    return {"rule_evidence": evidence, "steps": [_step("collect_rule_evidence", detail)]}


def _build_sources(state: WorkflowState) -> list[SourceEntry]:
    """Sub-task chunks first (in sub-task order), then the rule evidence; one entry per file and section."""
    results = state.get("results") or {}
    docs = [doc for i in sorted(results) for doc in results[i]["documents"]]
    seen: dict[tuple[str, str], SourceEntry] = {}
    for doc in docs + list(state.get("rule_evidence") or []):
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
        for doc in results[i]["documents"] if i in results else []:
            meta = doc["metadata"]
            text = _one_line(doc["text"], CHUNK_PROMPT_CHARS)
            key = (meta["source"], meta["section"], text)
            if key not in seen:
                seen.add(key)
                lines.append(f"- [{meta['source']} – {meta['section']}] {text}")
    evidence = state.get("rule_evidence") or []
    if evidence:
        lines.append("Policy text behind the compliance rules:")
    for doc in evidence:
        meta = doc["metadata"]
        text = _one_line(doc["text"], CHUNK_PROMPT_CHARS)
        key = (meta["source"], meta["section"], text)
        if key not in seen:
            seen.add(key)
            lines.append(f"- [{meta['source']} – {meta['section']}] ({', '.join(doc['rule_ids'])}) {text}")
    lines.append("")
    lines += [f"Could not answer: {gap} (no relevant sources found)" for gap in gaps]
    if state.get("compliance_result"):
        lines.append(_compliance_line(state["compliance_result"]))
    return "\n".join(lines)


@_node("synthesize_answer")
def synthesize_answer(state: WorkflowState) -> dict:
    gaps = _unanswered(state)
    if not _evidence_docs(state) and not state.get("compliance_result"):
        # Nothing to answer from: a fixed abstention. Asked anyway, a small model answers
        # from its own knowledge and invents a source file (seen with llama3.2:3b).
        lines = [f"Could not answer: {gap} (no relevant sources found)" for gap in gaps]
        answer = "\n".join([NO_SOURCES_ANSWER, *lines])
        detail = f"no relevant sources: {len(gaps)} sub-task(s) could not be answered (no LLM call)"
        return {"answer": answer, "sources": [], "answer_attempts": (state.get("answer_attempts") or 0) + 1,
                "steps": [_step("synthesize_answer", detail)]}
    prompt = _answer_prompt(state, gaps)
    feedback = state.get("answer_feedback")
    if feedback:  # verify_answer rejected the previous draft
        prompt += (f"\n\nA previous draft was rejected: {feedback}. Write the answer again using only "
                   "the sources above; leave out anything they do not state.")
    answer = get_llm().invoke("answer", prompt).strip()
    # The answer must name every gap and every failed rule, whatever the model wrote.
    missing = [f"Could not answer: {gap} (no relevant sources found)" for gap in gaps if gap not in answer]
    compliance = state.get("compliance_result") or {}
    if compliance and any(r["rule_id"] not in answer for r in _failed_rules(compliance)):
        missing.append(_compliance_line(compliance))
    if missing:
        answer = "\n".join(filter(None, [answer, *missing]))
    sources = _build_sources(state)
    drafts = (state.get("answer_attempts") or 0) + 1
    detail = f"answer from {len(sources)} source(s)"
    if gaps:
        detail += f"; {len(gaps)} sub-task(s) could not be answered"
    if drafts > 1:
        detail += " (rewritten after verification)"
    return {"answer": answer, "sources": sources, "answer_attempts": drafts,
            "steps": [_step("synthesize_answer", detail)]}


def _evidence_docs(state: WorkflowState) -> list[dict[str, Any]]:
    results = state.get("results") or {}
    return [d for i in sorted(results) for d in results[i]["documents"]] + list(state.get("rule_evidence") or [])


def judge_prompt(question: str, answer: str, docs: list[dict[str, Any]]) -> str:
    """The ``judge`` prompt: the question, the retrieved chunks, then the answer (used by
    ``verify_answer`` and by the evaluation's ``--judge``)."""
    lines = [f"Question: {question}", "", "Sources:"]
    seen: set[tuple[str, str]] = set()
    for doc in docs:
        meta = doc["metadata"]
        key = (meta["source"], meta["section"])
        if key not in seen:
            seen.add(key)
            lines.append(f"- [{meta['source']} – {meta['section']}] {_one_line(doc['text'], JUDGE_CHUNK_CHARS)}")
    if not seen:
        lines.append("(none)")
    return "\n".join(lines + ["", f"Answer: {answer}"])


@_node("verify_answer")
def verify_answer(state: WorkflowState) -> dict:
    """Check the draft against its sources: cited files must be sources, claims supported."""
    drafts = state.get("answer_attempts") or 1
    if not config.verify_answer_enabled():
        step = _step("verify_answer", "answer verification off", "skipped")
        return {"verification": {"checked": False}, "steps": [step]}
    answer = state.get("answer") or ""
    docs = _evidence_docs(state)
    source_files = {d["metadata"]["source"] for d in docs}
    unsupported = sorted(set(_CITED_FILE.findall(answer)) - source_files)
    if not docs:  # nothing retrieved: the answer can only say it could not answer
        judge = "not needed"
    elif not config.verify_judge_enabled():
        judge = "off"
    else:
        try:
            raw = get_llm().invoke("judge", judge_prompt(state["question"], answer, docs))
            judge = "yes" if raw.strip().lower().startswith("yes") else "no"
        except Exception as exc:  # noqa: BLE001 - an unavailable judge must not fail the answer
            logger.warning("verify_answer: judge failed (%s): checking citations only", exc)
            judge = "error"
    faithful = not unsupported and judge != "no"
    verification = {"checked": True, "faithful": faithful, "judge": judge,
                    "unsupported_citations": unsupported, "drafts": drafts}
    if faithful:
        detail = f"supported by {len(source_files)} source file(s) (judge: {judge})"
        return {"verification": verification, "answer_feedback": None, "steps": [_step("verify_answer", detail)]}
    reasons = []
    if unsupported:
        reasons.append(f"it cites {', '.join(unsupported)}, which no search returned")
    if judge == "no":
        reasons.append("the judge found statements the sources do not support")
    feedback = " and ".join(reasons)
    if drafts < MAX_ANSWER_DRAFTS:
        step = _step("verify_answer", f"not supported: {feedback}; rewriting once", "retry")
        return {"verification": verification, "answer_feedback": feedback, "steps": [step]}
    step = _step("verify_answer", f"still not supported after a rewrite ({feedback}): answer flagged", "failed")
    answer = f"{answer}\n\n{UNVERIFIED_NOTE}"
    return {"verification": verification, "answer": answer, "steps": [step]}


def route_after_verify(state: WorkflowState) -> str:
    """Conditional edge after ``verify_answer``: one rewrite of an unsupported answer."""
    if state.get("answer_feedback") and (state.get("answer_attempts") or 1) < MAX_ANSWER_DRAFTS:
        return "synthesize_answer"
    return END


# ----------------------------------------------------------------------------- graph
def build_workflow():
    graph = StateGraph(WorkflowState)
    graph.add_node("decompose", decompose)
    graph.add_node("extract_compliance_params", extract_compliance_params)
    graph.add_node("research_subtask", research_subtask)
    graph.add_node("check_completeness", check_completeness)
    graph.add_node("run_compliance_check", run_compliance_check)
    graph.add_node("collect_rule_evidence", collect_rule_evidence)
    graph.add_node("synthesize_answer", synthesize_answer)
    graph.add_edge(START, "decompose")
    graph.add_edge("decompose", "extract_compliance_params")
    graph.add_conditional_edges("extract_compliance_params", _sends, ["research_subtask"])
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
    graph.add_edge("run_compliance_check", "collect_rule_evidence")
    graph.add_edge("collect_rule_evidence", "synthesize_answer")
    graph.add_node("verify_answer", verify_answer)
    graph.add_edge("synthesize_answer", "verify_answer")
    graph.add_conditional_edges("verify_answer", route_after_verify,
                                {"synthesize_answer": "synthesize_answer", END: END})
    return graph.compile()


workflow_graph = build_workflow()


def initial_state(question: str) -> WorkflowState:
    return WorkflowState(
        question=question,
        subtasks=[],
        results={},
        attempts={},
        compliance_params={},
        compliance_result={},
        rule_evidence=[],
        answer="",
        answer_attempts=0,
        answer_feedback=None,
        verification={},
        sources=[],
        steps=[],
        timings={},
        call_counts={},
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
