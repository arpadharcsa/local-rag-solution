# 4. Bounded loops instead of relying on the recursion limit

Date: 2026-12-13

## Status

Accepted

## Context

Two loops can retry: query rewriting in the RAG subgraph and answer rewriting after verification. A small
model can keep failing the same way (`llama3.2:3b` once spent 16 rewrites on an off-topic question).

## Decision

Bound both loops in the routing functions: at most `GOVASSIST_MAX_REWRITES` (2) rewrites per sub-task,
no rewrite at all when nothing in the index is near the question, and at most `MAX_ANSWER_DRAFTS` (2)
drafts. LangGraph's recursion limit (25) stays only as a safety net.

## Consequences

- Every run terminates with a defined outcome: an explicit "could not answer" line, or an answer with a
  visible "could not confirm" note.
- Worst-case latency is bounded and predictable.
