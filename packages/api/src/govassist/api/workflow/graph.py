"""Wiring of the main workflow graph, and how to run it."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from govassist.core.timing import use_accumulator

from ..state import ResearchTask, WorkflowState
from .nodes import (
    NodeFailedError,
    check_completeness,
    collect_rule_evidence,
    decompose,
    extract_compliance_params,
    research_sends,
    research_subtask,
    route_after_check,
    route_after_verify,
    run_compliance_check,
    synthesize_answer,
    verify_answer,
)

# Worst case: decompose, extract, 2 x (research, check), compliance, evidence,
# 2 x (answer, verify) = 11 steps.
RECURSION_LIMIT = 25


def build_workflow() -> CompiledStateGraph:
    """Compile the main graph (see the package docstring for its shape)."""
    graph = StateGraph(WorkflowState)
    graph.add_node("decompose", decompose)
    graph.add_node("extract_compliance_params", extract_compliance_params)
    graph.add_node("research_subtask", research_subtask, input_schema=ResearchTask)  # gets a Send payload
    graph.add_node("check_completeness", check_completeness)
    graph.add_node("run_compliance_check", run_compliance_check)
    graph.add_node("collect_rule_evidence", collect_rule_evidence)
    graph.add_node("synthesize_answer", synthesize_answer)
    graph.add_node("verify_answer", verify_answer)

    graph.add_edge(START, "decompose")
    graph.add_edge("decompose", "extract_compliance_params")
    graph.add_conditional_edges("extract_compliance_params", research_sends, ["research_subtask"])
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


def _run_config() -> RunnableConfig:
    return {"recursion_limit": RECURSION_LIMIT}


def run(question: str) -> dict[str, Any]:
    """Run the workflow on one question and return the final state.

    A failing node's own exception is raised, so callers see e.g. the ``ConnectionError``.
    """
    with use_accumulator():
        try:
            return workflow_graph.invoke(initial_state(question), config=_run_config())
        except NodeFailedError as exc:
            raise exc.cause from exc


def stream(question: str) -> Iterator[dict[str, Any]]:
    """Yield ``{node_name: update}`` after each node, as LangGraph ``stream_mode="updates"``.

    A failing node is raised as :class:`NodeFailedError`, which names the node.
    """
    with use_accumulator():
        yield from workflow_graph.stream(initial_state(question), config=_run_config(), stream_mode="updates")


def export_mermaid() -> str:
    """The main graph as Mermaid source (RAG subgraph nodes are not part of it)."""
    return workflow_graph.get_graph().draw_mermaid()
