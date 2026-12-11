"""Writing the answer: the answer and judge prompts, citations, sources and the compliance line.

Pure functions of the workflow state; the nodes in :mod:`.nodes` call them.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from ..state import SourceEntry, WorkflowState

# 200 left llama3.2:3b filling gaps from its own knowledge
CHUNK_PROMPT_CHARS = 500
JUDGE_CHUNK_CHARS = 500
NO_SOURCES_ANSWER = "No relevant sources were found in the knowledge base, so this question could not be answered."
UNVERIFIED_NOTE = "Note: an automatic check could not confirm every statement above against the cited sources."
REWRITE_INSTRUCTION = (
    "\n\nA previous draft was rejected: {feedback}. Write the answer again using only "
    "the sources above; leave out anything they do not state."
)

Chunk = Mapping[str, Any]  # {text, metadata, distance} plus ``rule_ids`` for rule evidence


# ------------------------------------------------------------------------ small parts
def citation(metadata: Mapping[str, Any]) -> str:
    """How a chunk is cited: ``"<file> – <section>"``."""
    return f"{metadata['source']} – {metadata['section']}"


def gap_line(subtask: str) -> str:
    """The line that reports a sub-task without relevant sources."""
    return f"Could not answer: {subtask} (no relevant sources found)"


def failed_rules(compliance_result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The rule results of the compliance check that did not pass."""
    return [rule for rule in compliance_result.get("results", []) if not rule["passed"]]


def cite_rules(rules: Iterable[Mapping[str, Any]]) -> str:
    """``"DR-01 (data-residency-policy.md), ..."``."""
    return ", ".join(f"{rule['rule_id']} ({rule['source']})" for rule in rules)


def compliance_line(compliance_result: Mapping[str, Any]) -> str:
    """The one-line verdict of the compliance check, as the answer states it."""
    if "error" in compliance_result:
        return f"Compliance check: not completed ({compliance_result.get('message') or compliance_result['error']})"
    failed = failed_rules(compliance_result)
    if failed:
        return f"Compliance check: FAIL. Failed rules: {cite_rules(failed)}"
    evaluated = len(compliance_result.get("results", []))
    return f"Compliance check: PASS ({evaluated} rules evaluated, none failed)"


def _one_line(text: str, limit: int) -> str:
    return " ".join(text.split())[:limit]


# -------------------------------------------------------------------- evidence/sources
def evidence_docs(state: WorkflowState) -> list[Chunk]:
    """Every chunk the answer may use: the sub-tasks' chunks in sub-task order, then the rule evidence."""
    results = state.get("results") or {}
    subtask_docs = [doc for i in sorted(results) for doc in results[i]["documents"]]
    return [*subtask_docs, *(state.get("rule_evidence") or [])]


def build_sources(state: WorkflowState) -> list[SourceEntry]:
    """The cited sources: one entry per file and section, in :func:`evidence_docs` order."""
    sources: dict[tuple[str, str], SourceEntry] = {}
    for doc in evidence_docs(state):
        meta = doc["metadata"]
        key = (meta["source"], meta["section"])
        if key not in sources:
            sources[key] = SourceEntry(
                source=meta["source"], section=meta["section"], doc_type=meta["doc_type"], label=citation(meta)
            )
    return list(sources.values())


# ----------------------------------------------------------------------------- prompts
def answer_prompt(state: WorkflowState, gaps: list[str]) -> str:
    """The ``answer`` prompt: ``- `` chunk bullets, ``Compliance`` and ``Could not answer`` lines."""
    seen: set[tuple[str, str, str]] = set()
    results = state.get("results") or {}
    lines = [f"Question: {state['question']}", ""]
    for i, subtask in enumerate(state["subtasks"]):
        lines.append(f"Sub-task {i + 1}: {subtask}")
        lines += _new_chunk_lines(results[i]["documents"] if i in results else [], seen)
    evidence = state.get("rule_evidence") or []
    if evidence:
        lines.append("Policy text behind the compliance rules:")
        lines += _new_chunk_lines(evidence, seen)
    lines.append("")
    lines += [gap_line(gap) for gap in gaps]
    if state.get("compliance_result"):
        lines.append(compliance_line(state["compliance_result"]))
    return "\n".join(lines)


def _new_chunk_lines(docs: Iterable[Chunk], seen: set[tuple[str, str, str]]) -> list[str]:
    """``- [file – section] (rule ids) text`` for each chunk not in ``seen`` yet; adds them to ``seen``."""
    lines = []
    for doc in docs:
        text = _one_line(doc["text"], CHUNK_PROMPT_CHARS)
        key = (doc["metadata"]["source"], doc["metadata"]["section"], text)
        if key in seen:
            continue
        seen.add(key)
        rules = f"({', '.join(doc['rule_ids'])}) " if doc.get("rule_ids") else ""
        lines.append(f"- [{citation(doc['metadata'])}] {rules}{text}")
    return lines


def judge_prompt(question: str, answer: str, docs: Iterable[Chunk]) -> str:
    """The ``judge`` prompt: the question, the retrieved chunks, then the answer.

    Used by ``verify_answer`` and by the evaluation's ``--judge``.
    """
    lines = [f"Question: {question}", "", "Sources:"]
    seen: set[tuple[str, str]] = set()
    for doc in docs:
        meta = doc["metadata"]
        key = (meta["source"], meta["section"])
        if key not in seen:
            seen.add(key)
            lines.append(f"- [{citation(meta)}] {_one_line(doc['text'], JUDGE_CHUNK_CHARS)}")
    if not seen:
        lines.append("(none)")
    return "\n".join([*lines, "", f"Answer: {answer}"])


def with_required_lines(answer: str, gaps: list[str], compliance_result: Mapping[str, Any]) -> str:
    """``answer`` plus a line for every gap and failed rule it does not mention, whatever the model wrote."""
    missing = [gap_line(gap) for gap in gaps if gap not in answer]
    if any(rule["rule_id"] not in answer for rule in failed_rules(compliance_result)):
        missing.append(compliance_line(compliance_result))
    return "\n".join(filter(None, [answer, *missing]))
