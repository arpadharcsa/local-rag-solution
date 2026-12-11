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
``run(question) -> dict``      the final :class:`govassist.api.state.WorkflowState`; a failing
                               node's own exception is raised
``stream(question)``           LangGraph ``stream_mode="updates"`` events, one per node run:
                               ``{node_name: {<state keys the node changed>}}``; a failing node
                               is raised as :class:`NodeFailedError`, which names it
``export_mermaid() -> str``    the main graph as a Mermaid diagram (for the README)

Modules: :mod:`.graph` (wiring, run, stream), :mod:`.nodes` (the nodes and conditional
edges), :mod:`.answer` (prompts, citations, sources), :mod:`.parsing` (reading the LLM's
``decompose`` / ``extract_params`` answers).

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

from .answer import NO_SOURCES_ANSWER, UNVERIFIED_NOTE, judge_prompt
from .graph import export_mermaid, initial_state, run, stream, workflow_graph
from .nodes import MAX_ANSWER_DRAFTS, NodeFailedError

__all__ = [
    "MAX_ANSWER_DRAFTS",
    "NO_SOURCES_ANSWER",
    "UNVERIFIED_NOTE",
    "NodeFailedError",
    "export_mermaid",
    "initial_state",
    "judge_prompt",
    "run",
    "stream",
    "workflow_graph",
]
