# RAG subgraph

`govassist.api.rag.graph.rag_graph` is a separately compiled LangGraph: `retrieve` → `grade_documents` →
(`rewrite_query` → `retrieve`) | END. The main workflow calls it once per sub-task from
`research_subtask`, and it can also run on its own:

```bash
uv run python -m govassist.api.rag.graph "Which region may we host customer data in?"
```

![](embed:ApiRagAndTools)

## Contract

| | |
|---|---|
| **Input** (`RagInput`) | `{"question": str}`, which is also the first search query |
| **Output** (`RagOutput`) | `documents`: relevant chunks `{text, metadata{source, doc_type, title, section}, distance}` |
| | `rewrites_used`: 0 to `GOVASSIST_MAX_REWRITES` (default 2) |
| | `steps`: `[{name, detail}]` in execution order; the UI nests them under the sub-task |
| | `no_relevant_sources`: true when nothing was graded relevant (`documents` is then empty) |

The subgraph has its own state (`RagState`) with working keys (`query`, `nothing_near`). The main
workflow sees only the four output keys.

![](embed:RagSubgraphRun)

## Grading

`govassist.api.rag.grading` decides which chunks are relevant, in two steps:

1. **Distance gate.** A chunk whose cosine distance to the question is above
   `GOVASSIST_GRADE_MAX_DISTANCE` (0.75) is irrelevant, with no LLM call. The cap is loose on purpose: the
   farthest relevant chunk in the evaluation set is at 0.62, and the off-topic questions' nearest chunks
   are at 0.79-0.90. When every chunk is over the cap, nothing in the knowledge base is near the
   question, so the subgraph does not rewrite either.
2. **One LLM call** grades the remaining chunks together and returns a JSON list of yes/no, one per
   chunk (`grade_batch`, a structured output). An unusable reply keeps every chunk it was asked about.

Relevance is always graded against the **question**, never against a rewritten query. A query that drifts
towards generic wording must not make an off-topic chunk "relevant". After a rewrite, the distances to the
question are recomputed with the embedding model.

## Rewrites

`route_after_grading` sends the subgraph to `rewrite_query` only when all three hold: nothing is relevant,
something was near the question, and rewrites are left. The LLM writes a better query (`rewrite`), and
`retrieve` searches again. On this knowledge base the first search nearly always finds something
relevant, so rewrites rarely fire (0.1 rewrite calls per question in the load test). They cost nothing
unless they do.
