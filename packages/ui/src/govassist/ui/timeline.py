"""The "Agent steps" timeline: one row per step record, rendered as plain markdown.

A workflow ``updates`` event carries the steps its node added. :func:`step_rows` turns
them into :class:`TimelineRow` values, with labels and details worded for people;
:func:`row_markdown` renders one row.
"""

from __future__ import annotations

from typing import Any, TypedDict

_STEP_LABELS = {
    "decompose": "Decompose",
    "extract_compliance_params": "Extract compliance parameters",
    "research_subtask": "Research sub-task",
    "check_completeness": "Completeness check",
    "run_compliance_check": "Compliance check",
    "collect_rule_evidence": "Collect rule evidence",
    "synthesize_answer": "Synthesize answer",
    "verify_answer": "Verify answer",
}
_RAG_STEP_LABELS = {"retrieve": "Retrieve", "grade_documents": "Grade", "rewrite_query": "Rewrite query"}
# (node, status) -> (label, detail or None to keep the step's own detail)
_RELABELLED = {
    ("extract_compliance_params", "skipped"): ("Compliance check skipped", "parameters not determinable"),
    ("check_completeness", "retry"): ("Searching again", None),
    ("verify_answer", "retry"): ("Answer not supported: rewriting", None),
}


class TimelineRow(TypedDict):
    """One row of the timeline (kept in the chat history, so plain data)."""

    label: str
    detail: str
    nested: list[str]  # extra lines under the detail
    status: str  # done | retry | failed | skipped
    duration: float  # seconds


def step_rows(node: str, update: dict[str, Any]) -> list[TimelineRow]:
    """Timeline rows for one node's ``updates`` event (one row per step record)."""
    return [_row(node, update, step) for step in update.get("steps") or []]


def _row(node: str, update: dict[str, Any], step: dict[str, Any]) -> TimelineRow:
    row = TimelineRow(
        label=_STEP_LABELS.get(node, node),
        detail=step.get("detail", ""),
        nested=[],
        status=step.get("status", "done"),
        duration=float(step.get("duration") or 0.0),
    )
    if node == "decompose":
        _describe_decomposition(row, update.get("subtasks") or [])
    elif node == "research_subtask" and update.get("results"):
        _describe_research(row, update)
    elif (node, row["status"]) in _RELABELLED:
        label, detail = _RELABELLED[(node, row["status"])]
        row["label"] = label
        row["detail"] = detail or row["detail"]
    return row


def _describe_decomposition(row: TimelineRow, subtasks: list[str]) -> None:
    row["detail"] = f"split into {_plural(len(subtasks), 'sub-task')}"
    row["nested"] = [f"({chr(ord('a') + i)}) {subtask}" for i, subtask in enumerate(subtasks)]


def _describe_research(row: TimelineRow, update: dict[str, Any]) -> None:
    i, result = next(iter(update["results"].items()))  # a branch reports its own sub-task
    row["label"] = f"Research sub-task {i + 1}"
    if result["no_relevant_sources"]:
        row["status"] = "failed"
        found = "no relevant sources"
    else:
        found = _plural(len(result["documents"]), "chunk")
    row["detail"] = f"{found}, {_plural(result['rewrites_used'], 'rewrite')}"
    if update["attempts"][i] > 1:
        row["detail"] += " (extra search)"
    rag_steps = result.get("rag_steps") or []
    rag_lines = [f"{_RAG_STEP_LABELS.get(step['name'], step['name'])}: {step['detail']}" for step in rag_steps]
    row["nested"] = [result["subtask"], *rag_lines]


def row_markdown(row: TimelineRow) -> str:
    """One timeline row: label, status word and duration, then the detail and nested lines."""
    paragraphs = [f"**{row['label']}** · {row['status'].capitalize()} · {row['duration']:.1f} s"]
    if row["detail"]:
        paragraphs.append(row["detail"])
    if row["nested"]:
        paragraphs.append("\n".join(f"- {line}" for line in row["nested"]))
    return "\n\n".join(paragraphs)


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"
