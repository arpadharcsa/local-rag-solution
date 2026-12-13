"""Wiring of the main workflow graph, and how to run it."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send

from govassist.core import config
from govassist.core.timing import use_accumulator

from ..state import ResearchTask, WorkflowState
from .nodes import (
    check_completeness,
    collect_rule_evidence,
    decompose,
    request_compliance_check,
    research_subtask,
    run_compliance_check,
    synthesize_answer,
    verify_answer,
)
from .steps import NodeFailedError

# Worst case: decompose, request, research, check, compliance, evidence,
# 2 x (answer, verify) = 10 steps.
RECURSION_LIMIT = 25


# ----------------------------------------------------------------- conditional edges
def research_sends(state: WorkflowState) -> list[Send]:
    """One parallel ``research_subtask`` branch per sub-task."""
    return [
        Send("research_subtask", ResearchTask(index=i, subtask=subtask)) for i, subtask in enumerate(state["subtasks"])
    ]


def route_to_compliance_or_answer(state: WorkflowState) -> str:
    """After ``check_completeness``: the compliance check when the LLM requested it, else the answer."""
    if state["compliance_params"]:
        return "run_compliance_check"
    return "synthesize_answer"


def route_after_verify(state: WorkflowState) -> str:
    """After ``verify_answer``: one rewrite of an unsupported answer, else the end."""
    if state["answer_feedback"] and state["answer_attempts"] < config.MAX_ANSWER_DRAFTS:
        return "synthesize_answer"
    return END


# ----------------------------------------------------------------- wiring and running
def build_workflow() -> CompiledStateGraph:
    """Compile the main graph (see the package docstring for its shape)."""
    graph = StateGraph(WorkflowState)
    graph.add_node("decompose", decompose)
    graph.add_node("request_compliance_check", request_compliance_check)
    graph.add_node("research_subtask", research_subtask, input_schema=ResearchTask)  # gets a Send payload
    graph.add_node("check_completeness", check_completeness)
    graph.add_node("run_compliance_check", run_compliance_check)
    graph.add_node("collect_rule_evidence", collect_rule_evidence)
    graph.add_node("synthesize_answer", synthesize_answer)
    graph.add_node("verify_answer", verify_answer)

    graph.add_edge(START, "decompose")
    graph.add_edge("decompose", "request_compliance_check")
    graph.add_conditional_edges("request_compliance_check", research_sends, ["research_subtask"])
    graph.add_edge("research_subtask", "check_completeness")
    graph.add_conditional_edges(
        "check_completeness",
        route_to_compliance_or_answer,
        {
            "run_compliance_check": "run_compliance_check",
            "synthesize_answer": "synthesize_answer",
        },
    )
    graph.add_edge("run_compliance_check", "collect_rule_evidence")
    graph.add_edge("collect_rule_evidence", "synthesize_answer")
    graph.add_edge("synthesize_answer", "verify_answer")
    graph.add_conditional_edges(
        "verify_answer",
        route_after_verify,
        {
            "synthesize_answer": "synthesize_answer",
            END: END,
        },
    )
    return graph.compile()


workflow_graph = build_workflow()


def initial_state(question: str) -> WorkflowState:
    """The state a run starts from: the question and an empty value for every other key."""
    return WorkflowState(
        question=question,
        subtasks=[],
        results={},
        unanswered=[],
        compliance_params={},
        compliance_result=None,
        rule_evidence=[],
        answer="",
        answer_attempts=0,
        answer_feedback=None,
        sources=[],
        steps=[],
    )


def _run_config() -> RunnableConfig:
    return {"recursion_limit": RECURSION_LIMIT}


def run(question: str) -> dict[str, Any]:
    """Run the workflow on one question: the final state plus the run's ``timings`` and ``call_counts``.

    ``timings`` is ``stage -> total seconds``: one entry per node name, ``retrieval`` (the
    searches) and ``llm.<prompt_kind>`` (LLM calls). ``call_counts`` is ``stage -> number of calls``
    with the same keys (e.g. ``llm.grade_batch`` = LLM gradings). Node times of parallel branches
    add up, so ``research_subtask`` can exceed the wall-clock time of the run.

    A failing node's own exception is raised, so callers see e.g. the ``ConnectionError``.
    """
    with use_accumulator() as timing:
        try:
            final = workflow_graph.invoke(initial_state(question), config=_run_config())
        except NodeFailedError as exc:
            raise exc.cause from exc
    calls = {stage: len(durations) for stage, durations in timing.calls().items()}
    return {**final, "timings": timing.totals(), "call_counts": calls}


async def stream(question: str) -> AsyncIterator[dict[str, Any]]:
    """Yield ``{node_name: update}`` after each node, as LangGraph ``stream_mode="updates"``.

    Asynchronous, so a server streams it from its event loop: LangGraph runs the (sync) nodes
    in worker threads with a copy of this context, so they all record into this run's timing
    accumulator (the totals are not streamed; see :func:`run`). A failing node is raised as
    :class:`NodeFailedError`, which names the node.
    """
    with use_accumulator():
        async for event in workflow_graph.astream(initial_state(question), config=_run_config(), stream_mode="updates"):
            yield event


def export_mermaid() -> str:
    """The main graph as Mermaid source (RAG subgraph nodes are not part of it)."""
    return workflow_graph.get_graph().draw_mermaid()
