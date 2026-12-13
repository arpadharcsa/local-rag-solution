# 2. RAG as a separately compiled subgraph

Date: 2026-12-13

## Status

Accepted

## Context

Retrieval, relevance grading and query rewriting form one loop that every sub-task needs. The brief asks
for a dedicated, modular RAG subgraph that the main workflow calls and that does not count among its nodes.

## Decision

Compile the RAG loop as its own `StateGraph` (`govassist.api.rag.graph.rag_graph`) with its own state and
a narrow contract: input `{question}`, output `documents`, `rewrites_used`, `steps`,
`no_relevant_sources`. The main workflow's `research_subtask` node invokes it once per sub-task.

## Consequences

- The main workflow only orchestrates; it never sees the subgraph's working keys (`query`, `nothing_near`).
- The subgraph runs and is tested on its own (`python -m govassist.api.rag.graph "<question>"`,
  `tests/integration/api/test_rag_graph.py`).
- Its steps are returned in `steps` and nested under the sub-task in the UI, because the subgraph runs
  inside that node and the main graph's update stream does not show its nodes.
