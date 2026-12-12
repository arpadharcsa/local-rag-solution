"""Main LangGraph workflow: decompose -> parallel research -> completeness routing -> compliance -> answer.

::

    decompose -> extract_compliance_params ==Send per sub-task==> research_subtask (parallel)
    research_subtask -> check_completeness                          (joins the branches)
    check_completeness --(compliance params found)--> run_compliance_check
    check_completeness --(no params)--> synthesize_answer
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
``run(question) -> dict``      the final :class:`govassist.api.state.WorkflowState` (the state
                               contract) plus the run's ``timings`` and ``call_counts``; a failing
                               node's own exception is raised
``stream(question)``           async: LangGraph ``stream_mode="updates"`` events, one per node run:
                               ``{node_name: {<state keys the node changed>}}``; a failing node
                               is raised as :class:`NodeFailedError`, which names it
``export_mermaid() -> str``    the main graph as a Mermaid diagram (for the README)

Modules: :mod:`.graph` (wiring, run, stream), :mod:`.nodes` (the nodes), :mod:`.routing` (the
conditional edges), :mod:`.steps` (node decorator and step records), :mod:`.answer` (answer
prompt, citations, sources), :mod:`.parsing` (reading the LLM's ``decompose`` /
``extract_params`` answers).
"""

from .answer import NO_SOURCES_ANSWER, UNVERIFIED_NOTE
from .graph import export_mermaid, initial_state, run, stream, workflow_graph
from .routing import MAX_ANSWER_DRAFTS
from .steps import NodeFailedError

__all__ = [
    "MAX_ANSWER_DRAFTS",
    "NO_SOURCES_ANSWER",
    "UNVERIFIED_NOTE",
    "NodeFailedError",
    "export_mermaid",
    "initial_state",
    "run",
    "stream",
    "workflow_graph",
]
