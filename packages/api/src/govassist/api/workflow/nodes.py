"""The main workflow's nodes, in the order they run (wired together in :mod:`.graph`).

Every node is a function of the state that returns its update. The
:func:`~.steps.workflow_node` decorator times the node and gives its steps their name and duration.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from govassist.core import config

from ..compliance.tool import ComplianceResult, InvalidParameter, RuleResult, compliance_tool
from ..llm import get_llm
from ..rag.graph import rag_graph
from ..rag.search_tool import search_tool
from ..state import ResearchTask, RuleEvidence, SubtaskResult, Verification, WorkflowState
from .answer import (
    NO_SOURCES_ANSWER,
    REWRITE_INSTRUCTION,
    UNVERIFIED_NOTE,
    answer_prompt,
    build_sources,
    cite_rules,
    evidence_docs,
    failed_rules,
    gap_line,
    with_required_lines,
)
from .parsing import ComplianceParams, Subtasks, clean_subtasks, complete_params, unstated_params
from .routing import MAX_ANSWER_DRAFTS
from .steps import step, workflow_node

logger = logging.getLogger(__name__)

EVIDENCE_CHUNKS_PER_DOCUMENT = 1
ONE_SUBTASK = "1 sub-task (the question as asked)"
NO_CITATION = "it names none of its sources"
PARAMS_NOT_DETERMINABLE = "parameters not determinable from the question: compliance check skipped"
_CITED_FILE = re.compile(rf"[\w.-]+(?:{'|'.join(re.escape(suffix) for suffix in config.KB_FILE_SUFFIXES)})\b")


@workflow_node("decompose")
def decompose(state: WorkflowState) -> dict[str, Any]:
    """Split the question into 1-4 sub-tasks (the question itself when the LLM's answer is not a usable list)."""
    question = state["question"]
    if not config.get_settings().decompose:  # ablation: plain RAG on the question as asked
        return {"subtasks": [question], "steps": [step("decomposition off: 1 sub-task (the question as asked)")]}
    llm = get_llm()
    try:
        subtasks = clean_subtasks(llm.invoke_structured("decompose", question, Subtasks))
    except ValueError as exc:  # pydantic ValidationError and LangChain OutputParserException
        logger.warning("decompose answer invalid (%s): using the question as the only sub-task", exc)
        subtasks = None
    if subtasks is None:
        return {"subtasks": [question], "steps": [step(ONE_SUBTASK)]}
    detail = f"{len(subtasks)} sub-task(s): " + " | ".join(subtasks)
    return {"subtasks": subtasks, "steps": [step(detail)]}


@workflow_node("extract_compliance_params")
def extract_compliance_params(state: WorkflowState) -> dict[str, Any]:
    """The question's compliance parameters and scenario; ``{}`` (check skipped) unless it states all three.

    A question that does not mention all three needs no LLM call: whatever the model
    answered, the check would be skipped.
    """
    question = state["question"]
    unstated = unstated_params(question)
    if unstated:
        detail = f"{', '.join(unstated)} not stated in the question: compliance check skipped"
        return {"compliance_params": {}, "steps": [step(detail, "skipped")]}
    llm = get_llm()
    try:
        params = complete_params(llm.invoke_structured("extract_params", question, ComplianceParams), question)
    except ValueError as exc:  # pydantic ValidationError and LangChain OutputParserException
        logger.warning("extract_params answer invalid (%s): compliance check skipped", exc)
        params = {}
    if not params:
        return {"compliance_params": {}, "steps": [step(PARAMS_NOT_DETERMINABLE, "skipped")]}
    detail = ", ".join(f"{name}={value}" for name, value in params.items())
    return {"compliance_params": params, "steps": [step(detail)]}


@workflow_node("research_subtask")
def research_subtask(state: ResearchTask) -> dict[str, Any]:
    """One parallel branch: research one sub-task.

    LangGraph hands the branch its ``Send`` payload as its state, not the workflow state.
    """
    i, subtask = state["index"], state["subtask"]
    out = rag_graph.invoke({"question": subtask})
    result = SubtaskResult(
        subtask=subtask,
        documents=out["documents"],
        rewrites_used=out["rewrites_used"],
        no_relevant_sources=out["no_relevant_sources"],
        rag_steps=list(out.get("steps") or []),
    )
    found = "no relevant sources" if result["no_relevant_sources"] else f"{len(result['documents'])} relevant chunk(s)"
    return {"results": {i: result}, "steps": [step(f"sub-task {i + 1}: {subtask} -> {found}")]}


@workflow_node("check_completeness")
def check_completeness(state: WorkflowState) -> dict[str, Any]:
    """Join of the parallel branches: which sub-tasks found no sources, and one step per sub-task."""
    results = state["results"]
    unanswered = [results[i]["subtask"] for i in sorted(results) if results[i]["no_relevant_sources"]]
    total = len(state["subtasks"])
    answered = total - len(unanswered)
    steps = []
    for i in sorted(results):
        if results[i]["no_relevant_sources"]:
            detail = f"sub-task {i + 1} has no relevant sources: it will be reported as unanswered"
            steps.append(step(detail, "failed"))
        else:
            steps.append(step(f"sub-task {i + 1} complete; {answered}/{total} sub-task(s) answered"))
    return {"unanswered": unanswered, "steps": steps}


@workflow_node("run_compliance_check")
def run_compliance_check(state: WorkflowState) -> dict[str, Any]:
    """Run the deterministic compliance tool on the extracted parameters."""
    result: ComplianceResult | InvalidParameter = compliance_tool.invoke(dict(state["compliance_params"]))
    if "error" in result:  # ComplianceParams admits only values the tool accepts: a programming error
        raise RuntimeError(f"the compliance tool rejected the workflow's parameters: {result}")
    failed = failed_rules(result)
    detail = f"{result['status'].upper()}: {len(result['results'])} rule(s) evaluated"
    detail += f"; failed: {cite_rules(failed)}" if failed else "; none failed"
    return {"compliance_result": result, "steps": [step(detail)]}


def _by_source(rules: list[RuleResult]) -> dict[str, list[RuleResult]]:
    """The rule results grouped by the document each rule comes from."""
    groups: dict[str, list[RuleResult]] = {}
    for rule in rules:
        groups.setdefault(rule["source"], []).append(rule)
    return groups


@workflow_node("collect_rule_evidence")
def collect_rule_evidence(state: WorkflowState) -> dict[str, Any]:
    """Search each document an evaluated rule comes from, with those rules' explanations."""
    result = state["compliance_result"]
    if not config.get_settings().rule_evidence:  # ablation
        return {"rule_evidence": [], "steps": [step("rule evidence off", "skipped")]}
    if not result or not result["results"]:
        return {"rule_evidence": [], "steps": [step("no evaluated rules: nothing to collect", "skipped")]}
    rules_by_source = _by_source(result["results"])
    evidence: list[RuleEvidence] = []
    for source, rules in rules_by_source.items():
        query = " ".join(rule["explanation"] for rule in rules)
        rule_ids = [rule["rule_id"] for rule in rules]
        evidence += [
            RuleEvidence(text=doc["text"], metadata=doc["metadata"], distance=doc["distance"], rule_ids=rule_ids)
            for doc in search_tool.invoke({"query": query, "k": EVIDENCE_CHUNKS_PER_DOCUMENT, "source": source})
        ]
    detail = (
        f"{len(evidence)} chunk(s) from {len(rules_by_source)} document(s) behind "
        f"{len(result['results'])} evaluated rule(s)"
    )
    return {"rule_evidence": evidence, "steps": [step(detail)]}


def _abstention(gaps: list[str], drafts: int) -> dict[str, Any]:
    """The update for a question with nothing to answer from: a fixed answer, no LLM call.

    Asked anyway, a small model answers from its own knowledge and invents a source file
    (seen with llama3.2:3b).
    """
    answer = "\n".join([NO_SOURCES_ANSWER, *(gap_line(gap) for gap in gaps)])
    detail = f"no relevant sources: {len(gaps)} sub-task(s) could not be answered (no LLM call)"
    return {"answer": answer, "sources": [], "answer_attempts": drafts, "steps": [step(detail)]}


@workflow_node("synthesize_answer")
def synthesize_answer(state: WorkflowState) -> dict[str, Any]:
    """Write the answer from the retrieved chunks, naming every gap and every failed rule."""
    gaps = state["unanswered"]
    drafts = state["answer_attempts"] + 1
    if not evidence_docs(state) and not state["compliance_result"]:
        return _abstention(gaps, drafts)
    prompt = answer_prompt(state)
    feedback = state["answer_feedback"]
    if feedback:  # verify_answer rejected the previous draft
        prompt += REWRITE_INSTRUCTION.format(feedback=feedback)
    answer = with_required_lines(get_llm().invoke("answer", prompt).strip(), gaps, state["compliance_result"])
    sources = build_sources(state)
    detail = f"answer from {len(sources)} source(s)"
    if gaps:
        detail += f"; {len(gaps)} sub-task(s) could not be answered"
    if drafts > 1:
        detail += " (rewritten after verification)"
    return {"answer": answer, "sources": sources, "answer_attempts": drafts, "steps": [step(detail)]}


@workflow_node("verify_answer")
def verify_answer(state: WorkflowState) -> dict[str, Any]:
    """Check the draft's citations: it names a source when there are any, and only files a search returned.

    A document title counts as naming the source: llama3.2:3b often cites "ADR-012 EU Hosting by
    Default" instead of the file, and a rewrite does not change that.
    """
    if not config.get_settings().verify_answer:
        return {"verification": Verification(checked=False), "steps": [step("answer verification off", "skipped")]}
    drafts, answer = state["answer_attempts"], state["answer"]
    sources = [doc["metadata"] for doc in evidence_docs(state)]
    source_files = {source["source"] for source in sources}
    cited_files = set(_CITED_FILE.findall(answer))
    unsupported = sorted(cited_files - source_files)
    names_a_title = any(source["title"].lower() in answer.lower() for source in sources)
    uncited = bool(sources) and not cited_files and not names_a_title
    verification = Verification(
        checked=True, faithful=not (unsupported or uncited), unsupported_citations=unsupported, drafts=drafts
    )
    if verification["faithful"]:
        detail = f"every cited file is among the {len(source_files)} source file(s)"
        return {"verification": verification, "answer_feedback": None, "steps": [step(detail)]}
    feedback = NO_CITATION if uncited else f"it cites {', '.join(unsupported)}, which no search returned"
    if drafts < MAX_ANSWER_DRAFTS:
        retry = step(f"not supported: {feedback}; rewriting once", "retry")
        return {"verification": verification, "answer_feedback": feedback, "steps": [retry]}
    flagged = step(f"still not supported after a rewrite ({feedback}): answer flagged", "failed")
    return {"verification": verification, "answer": f"{answer}\n\n{UNVERIFIED_NOTE}", "steps": [flagged]}
