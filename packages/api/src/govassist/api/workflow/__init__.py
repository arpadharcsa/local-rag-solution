"""Main LangGraph workflow: decompose -> parallel research -> completeness routing -> compliance -> answer.

::

    decompose -> request_compliance_check ==Send per sub-task==> research_subtask (parallel)
    research_subtask -> check_completeness                          (joins the branches)
    check_completeness --(compliance check requested)--> run_compliance_check
    check_completeness --(not requested)--> synthesize_answer
    run_compliance_check -> collect_rule_evidence -> synthesize_answer
    synthesize_answer -> verify_answer
    verify_answer --(unsupported, one rewrite left)--> synthesize_answer
    verify_answer --(supported, or rewritten once already)--> END

The sub-tasks are independent, so they are researched in parallel (map-reduce with
LangGraph ``Send``): the latency of a question is that of its slowest sub-task, not the
sum. ``research_subtask`` calls the separately compiled RAG subgraph
(:data:`govassist.api.rag.graph.rag_graph`), whose nodes are not part of this graph.

``request_compliance_check`` offers the compliance tool to the LLM, which calls it or not and
chooses the arguments; ``run_compliance_check`` runs that call. The verdict itself is plain code.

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

Modules: :mod:`.graph` (wiring, conditional edges, run, stream), :mod:`.nodes` (the
nodes), :mod:`.steps` (node decorator and step records), :mod:`.answer` (answer
prompt, citations, sources), :mod:`.parsing` (reading the LLM's
``decompose`` answer and tool-call arguments).
"""

from .answer import NO_SOURCES_ANSWER, UNVERIFIED_NOTE
from .graph import export_mermaid, initial_state, run, stream, workflow_graph
from .steps import NodeFailedError

__all__ = [
    "NO_SOURCES_ANSWER",
    "UNVERIFIED_NOTE",
    "NodeFailedError",
    "export_mermaid",
    "initial_state",
    "run",
    "stream",
    "workflow_graph",
]
