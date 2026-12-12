"""RAG subgraph: retrieve -> grade_documents -> (rewrite_query -> retrieve) | finish.

    from govassist.api.rag.graph import rag_graph
    rag_graph.invoke({"question": "Which region may we host customer data in?"})
    # -> {documents, rewrites_used, steps, no_relevant_sources}

Input is ``{question}``; the output has exactly the four keys of
:class:`govassist.api.rag.state.RagOutput`. :mod:`.grading` decides which chunks are relevant.
At most ``GOVASSIST_MAX_REWRITES`` (default 2) rewrites happen, so the loop always terminates.
When nothing is relevant the result is ``documents == []`` with ``no_relevant_sources == True``.

CLI: ``python -m govassist.api.rag.graph "<question>"``
"""

from __future__ import annotations

import argparse
import logging
import sys

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from govassist.core import config
from govassist.core.store import IndexNotBuiltError

from ..llm import get_llm
from .grading import Grading, grade
from .search_tool import search_tool
from .state import RagInput, RagOutput, RagState


def retrieve(state: RagState) -> RagState:
    """Search the index with the current query (the question until a rewrite)."""
    query = state.get("query") or state["question"]
    docs = search_tool.invoke({"query": query})
    return {
        "query": query,
        "documents": docs,
        "rewrites_used": state.get("rewrites_used", 0),
        "steps": [{"name": "retrieve", "detail": f"query={query!r} -> {len(docs)} chunks"}],
    }


def grade_documents(state: RagState) -> RagState:
    """Keep the retrieved chunks that are relevant to the question."""
    docs = state.get("documents", [])
    grading = grade(get_llm(), state, docs) if docs else Grading([], "nothing to grade")
    graded = [doc for doc, relevant in zip(docs, grading.verdicts, strict=True) if relevant]
    detail = f"{len(graded)}/{len(docs)} chunks relevant ({grading.how})"
    if grading.nothing_near:
        detail += "; nothing in the knowledge base is near the question: no rewrite"
    return {
        "graded": graded,
        "nothing_near": grading.nothing_near,
        "steps": [{"name": "grade_documents", "detail": detail}],
    }


def rewrite_query(state: RagState) -> RagState:
    """Ask the LLM for a better search query."""
    new_query = get_llm().invoke("rewrite", state.get("query") or state["question"]).strip()
    used = state.get("rewrites_used", 0) + 1
    limit = config.get_settings().max_rewrites
    return {
        "query": new_query,
        "rewrites_used": used,
        "steps": [{"name": "rewrite_query", "detail": f"rewrite {used}/{limit}: {new_query!r}"}],
    }


def route_after_grading(state: RagState) -> str:
    """After grading: rewrite and search again while nothing is relevant and rewrites are left."""
    # No chunk near the question: the topic is not in the knowledge base, and rewording the
    # query does not change that (llama3.2:3b spent 16 rewrites on a Kubernetes question).
    if state.get("graded") or state.get("nothing_near"):
        return "finish"
    if state.get("rewrites_used", 0) < config.get_settings().max_rewrites:
        return "rewrite_query"
    return "finish"


def finish(state: RagState) -> RagState:
    """The subgraph's result: the relevant chunks, or the no-relevant-sources flag."""
    graded = state.get("graded", [])
    return {"documents": graded, "no_relevant_sources": not graded}


def build_rag_graph() -> CompiledStateGraph:
    """Compile the RAG subgraph (see the module docstring for its shape)."""
    graph = StateGraph(RagState, input_schema=RagInput, output_schema=RagOutput)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade_documents", grade_documents)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("finish", finish)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents", route_after_grading, {"rewrite_query": "rewrite_query", "finish": "finish"}
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("finish", END)
    return graph.compile()


rag_graph = build_rag_graph()


def main(argv: list[str] | None = None) -> int:
    """``python -m govassist.api.rag.graph``: run the subgraph on one question and print its steps."""
    parser = argparse.ArgumentParser(description="Run the RAG subgraph on one question.")
    parser.add_argument("question")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    try:
        result = rag_graph.invoke({"question": args.question})
    except IndexNotBuiltError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"LLM model: {get_llm().model}")
    print("Steps:")
    for step in result["steps"]:
        print(f"  - {step['name']}: {step['detail']}")
    print(f"Rewrites used: {result['rewrites_used']}")
    if result["no_relevant_sources"]:
        print("Result: no relevant sources found")
    else:
        print("Sources:")
        for doc in result["documents"]:
            m = doc["metadata"]
            print(f"  - {m['source']} - {m['section']} ({m['doc_type']}, distance {doc['distance']:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
