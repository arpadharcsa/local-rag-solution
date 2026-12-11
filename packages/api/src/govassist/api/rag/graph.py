"""RAG subgraph: retrieve -> grade_documents -> (rewrite_query -> retrieve) | finish.

    from govassist.api.rag.graph import rag_graph
    rag_graph.invoke({"question": "Which region may we host customer data in?"})
    # -> {documents, rewrites_used, steps, no_relevant_sources}

Input is ``{question}`` (plus an optional first search ``query``); the output has
exactly the four keys of :class:`govassist.api.rag.state.RagOutput`. Grading: a chunk
farther than ``GRADE_MAX_DISTANCE`` from the question is irrelevant without an LLM call;
the LLM answers yes/no for the rest. A chunk is graded against the *question*, never
against a rewritten or broadened search query: a query that drifts towards generic
governance wording must not make an off-topic chunk "relevant". At most ``config.max_rewrites()`` (default 2) rewrites
happen, so the loop always terminates. When nothing is relevant the result is
``documents == []`` with ``no_relevant_sources == True``.

CLI: ``python -m govassist.api.rag.graph "<question>"``
"""

from __future__ import annotations

import argparse
import logging
import sys

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from govassist.core import config
from govassist.core.store import IndexNotBuiltError, RetrievedChunk, embed, search
from govassist.core.timing import timed

from ..llm import BaseLLM, get_llm
from ..llm_output import first_json_value, is_yes
from .state import RagInput, RagOutput, RagState

logger = logging.getLogger(__name__)


@timed("retrieval")
def _search(query: str) -> list[RetrievedChunk]:
    return search(query, k=config.TOP_K)


def retrieve(state: RagState) -> RagState:
    """Search the index with the current query (the question until a rewrite)."""
    query = state.get("query") or state["question"]
    docs = _search(query)
    return {
        "query": query,
        "documents": docs,
        "rewrites_used": state.get("rewrites_used", 0),
        "steps": [{"name": "retrieve", "detail": f"query={query!r} -> {len(docs)} chunks"}],
    }


def _grade_prompt(question: str, doc: RetrievedChunk) -> str:
    meta = doc["metadata"]
    return f"Question: {question}\nChunk ({meta['source']} - {meta['section']}): {doc['text']}"


def _grade_batch_prompt(question: str, docs: list[RetrievedChunk]) -> str:
    parts = [f"Question: {question}"]
    for n, doc in enumerate(docs, 1):
        meta = doc["metadata"]
        parts.append(f"Chunk {n} ({meta['source']} - {meta['section']}): {doc['text']}")
    # A small model copies the length of any example list, so the count is stated per prompt.
    parts.append(f"Reply with a JSON list of exactly {len(docs)} verdicts, one per chunk 1-{len(docs)}.")
    return "\n\n".join(parts)


def _parse_verdicts(raw: str, n: int) -> list[bool] | None:
    """``n`` yes/no verdicts from the model's JSON list, or None when it is not exactly that."""
    items = first_json_value(raw, "[")
    if not isinstance(items, list) or len(items) != n:
        return None
    verdicts = []
    for item in items:
        if isinstance(item, bool):
            verdicts.append(item)
        elif isinstance(item, str) and item.strip().lower() in ("yes", "no"):
            verdicts.append(item.strip().lower() == "yes")
        else:
            return None
    return verdicts


def _llm_verdicts(llm: BaseLLM, question: str, docs: list[RetrievedChunk]) -> tuple[list[bool], str]:
    """LLM relevance verdicts for ``docs`` and how they were obtained (for the step log).

    ``GRADE_MODE=batch`` (default) grades every chunk in one call; an answer that is not a
    JSON list of exactly one yes/no per chunk falls back to one call per chunk.
    """
    if config.grade_mode() == "batch" and len(docs) > 1:
        raw = llm.invoke("grade_batch", _grade_batch_prompt(question, docs))
        verdicts = _parse_verdicts(raw, len(docs))
        if verdicts is not None:
            return verdicts, "1 batch call"
        logger.warning("Batch grading answer unusable (%r): grading chunk by chunk", raw[:80])
        how = "batch answer unusable, 1 call per chunk"
    else:
        how = "1 call per chunk"
    verdicts = [is_yes(llm.invoke("grade", _grade_prompt(question, d))) for d in docs]
    return verdicts, how


def _gated_llm_verdicts(llm: BaseLLM, state: RagState, docs: list[RetrievedChunk]) -> tuple[list[bool], str, bool]:
    """LLM verdicts for the chunks within ``GRADE_MAX_DISTANCE`` of the question.

    The rest are irrelevant without an LLM call (and when none is near, no call is made at
    all). The third value is True when no chunk is near the question at all.
    """
    cap = config.llm_grade_max_distance()
    if cap is None:
        return (*_llm_verdicts(llm, state["question"], docs), False)
    near = [i for i, d in enumerate(_distances_to_question(state, docs)) if d <= cap]
    far = len(docs) - len(near)
    if not near:
        return [False] * len(docs), f"all over the distance cap {cap:.2f}, no LLM call", True
    near_verdicts, how = _llm_verdicts(llm, state["question"], [docs[i] for i in near])
    verdicts = [False] * len(docs)
    for i, verdict in zip(near, near_verdicts, strict=True):
        verdicts[i] = verdict
    return verdicts, f"{how}; {far} over the distance cap" if far else how, False


def _distances_to_question(state: RagState, docs: list[RetrievedChunk]) -> list[float]:
    """Cosine distance of each chunk to the question (not to the search query)."""
    question = state["question"]
    if (state.get("query") or question) == question:
        return [doc["distance"] for doc in docs]  # Chroma already measured it against the question
    q, *chunks = embed([question] + [doc["text"] for doc in docs])  # unit vectors: dot product = cosine
    return [1.0 - float(q @ v) for v in chunks]


def grade_documents(state: RagState) -> RagState:
    """Keep the retrieved chunks that are relevant to the question."""
    docs = state.get("documents", [])
    nothing_near = False
    if docs:
        verdicts, how, nothing_near = _gated_llm_verdicts(get_llm(), state, docs)
    else:
        verdicts, how = [], "nothing to grade"
    graded = [doc for doc, relevant in zip(docs, verdicts, strict=True) if relevant]
    detail = f"{len(graded)}/{len(docs)} chunks relevant ({how})"
    if nothing_near:
        detail += "; nothing in the knowledge base is near the question: no rewrite"
    return {"graded": graded, "nothing_near": nothing_near, "steps": [{"name": "grade_documents", "detail": detail}]}


def rewrite_query(state: RagState) -> RagState:
    """Ask the LLM for a better search query."""
    new_query = get_llm().invoke("rewrite", state.get("query") or state["question"]).strip()
    used = state.get("rewrites_used", 0) + 1
    return {
        "query": new_query,
        "rewrites_used": used,
        "steps": [{"name": "rewrite_query", "detail": f"rewrite {used}/{config.max_rewrites()}: {new_query!r}"}],
    }


def route_after_grading(state: RagState) -> str:
    """After grading: rewrite and search again while nothing is relevant and rewrites are left."""
    # No chunk near the question: the topic is not in the knowledge base, and rewording the
    # query does not change that (llama3.2:3b spent 16 rewrites on a Kubernetes question).
    if state.get("graded") or state.get("nothing_near"):
        return "finish"
    if state.get("rewrites_used", 0) < config.max_rewrites():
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
