"""RAG subgraph: retrieve -> grade_documents -> (rewrite_query -> retrieve) | finish.

    from govassist.rag.graph import rag_graph
    rag_graph.invoke({"question": "Which region may we host customer data in?"})
    # -> {documents, rewrites_used, steps, no_relevant_sources}

Input is ``{question}`` only; the output has exactly the four keys of
:class:`govassist.rag.state.RagOutput`. Grading: the LLM answers yes/no per chunk in
ollama mode; in dummy mode a chunk is relevant when its cosine distance is at most
``config.DUMMY_RELEVANCE_MAX_DISTANCE``. At most ``config.MAX_REWRITES`` rewrites
happen, so the loop always terminates. When nothing is relevant the result is
``documents == []`` with ``no_relevant_sources == True``.

CLI: ``python -m govassist.rag.graph "<question>"``
"""
from __future__ import annotations

import argparse
import logging
import sys

from langgraph.graph import END, START, StateGraph

from .. import config
from ..ingest import IndexNotBuiltError, search
from ..llm import get_llm
from ..timing import timed
from .state import RagInput, RagOutput, RagState

logger = logging.getLogger(__name__)


@timed("retrieval")
def _search(query: str):
    return search(query, k=config.TOP_K)


def retrieve(state: RagState) -> dict:
    query = state.get("query") or state["question"]
    docs = _search(query)
    return {
        "query": query,
        "documents": docs,
        "rewrites_used": state.get("rewrites_used", 0),
        "steps": [{"name": "retrieve", "detail": f"query={query!r} -> {len(docs)} chunks"}],
    }


def _grade_prompt(question: str, doc: dict) -> str:
    meta = doc["metadata"]
    return f"Question: {question}\nChunk ({meta['source']} - {meta['section']}): {doc['text']}"


def grade_documents(state: RagState) -> dict:
    llm = get_llm()
    question = state["question"]
    graded = []
    for doc in state.get("documents", []):
        if llm.mode == "dummy":
            relevant = doc["distance"] <= config.DUMMY_RELEVANCE_MAX_DISTANCE
        else:
            relevant = llm.invoke("grade", _grade_prompt(question, doc)).strip().lower().startswith("yes")
        if relevant:
            graded.append(doc)
    total = len(state.get("documents", []))
    return {
        "graded": graded,
        "steps": [{"name": "grade_documents", "detail": f"{len(graded)}/{total} chunks relevant"}],
    }


def rewrite_query(state: RagState) -> dict:
    new_query = get_llm().invoke("rewrite", state.get("query") or state["question"]).strip()
    used = state.get("rewrites_used", 0) + 1
    return {
        "query": new_query,
        "rewrites_used": used,
        "steps": [{"name": "rewrite_query", "detail": f"rewrite {used}/{config.MAX_REWRITES}: {new_query!r}"}],
    }


def route_after_grading(state: RagState) -> str:
    if state.get("graded"):
        return "finish"
    if state.get("rewrites_used", 0) < config.MAX_REWRITES:
        return "rewrite_query"
    return "finish"


def finish(state: RagState) -> dict:
    graded = state.get("graded", [])
    return {"documents": graded, "no_relevant_sources": not graded}


def build_rag_graph():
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
    parser = argparse.ArgumentParser(description="Run the RAG subgraph on one question.")
    parser.add_argument("question")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    try:
        result = rag_graph.invoke({"question": args.question})
    except IndexNotBuiltError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"LLM mode: {get_llm().mode}")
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
