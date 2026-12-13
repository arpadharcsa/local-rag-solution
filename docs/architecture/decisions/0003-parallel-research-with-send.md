# 3. Parallel research of sub-tasks with LangGraph Send

Date: 2026-12-13

## Status

Accepted

## Context

A multi-topic question is decomposed into up to 4 sub-tasks. They are independent of each other, and
each needs at least one search and one grading call.

## Decision

Fan out with LangGraph `Send`: one `research_subtask` branch per sub-task, joined by
`check_completeness`. Each branch writes only its own entry of `results`, which a merge reducer combines.

## Consequences

- A question waits for its slowest sub-task, not for the sum of them, provided the LLM server decodes in
  parallel (`OLLAMA_NUM_PARALLEL=4` in compose; Ollama's default is 1).
- On one GPU the gain is bounded: 4 parallel requests share it (27% more throughput for 4 users, not 4x).
- Node and call times of parallel branches add up in `timings`, so per-node shares can exceed 100%.
