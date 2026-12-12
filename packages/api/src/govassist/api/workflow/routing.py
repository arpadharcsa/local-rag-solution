"""The main workflow's conditional edges (wired together in :mod:`.graph`)."""

from __future__ import annotations

from langgraph.graph import END
from langgraph.types import Send

from ..state import ResearchTask, WorkflowState

MAX_ANSWER_DRAFTS = 2  # the first answer plus at most one rewrite after verify_answer


def research_sends(state: WorkflowState) -> list[Send]:
    """One parallel ``research_subtask`` branch per sub-task."""
    return [
        Send("research_subtask", ResearchTask(index=i, subtask=subtask)) for i, subtask in enumerate(state["subtasks"])
    ]


def route_to_compliance_or_answer(state: WorkflowState) -> str:
    """After ``check_completeness``: the compliance check when parameters were found, else the answer."""
    if state["compliance_params"]:
        return "run_compliance_check"
    return "synthesize_answer"


def route_after_verify(state: WorkflowState) -> str:
    """After ``verify_answer``: one rewrite of an unsupported answer, else the end."""
    if state["answer_feedback"] and state["answer_attempts"] < MAX_ANSWER_DRAFTS:
        return "synthesize_answer"
    return END
