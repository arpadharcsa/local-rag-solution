# 12. Distance gate before LLM relevance grading

Date: 2026-12-13

## Status

Accepted

## Context

Every retrieved chunk needs a relevance verdict. LLM grading costs a call, and an off-topic question
(football, Kubernetes) should be refused without spending one. An early version answered an off-topic
question from the AI policy because a broadened query was graded against its own wording.

## Decision

Reject chunks whose cosine distance to the question exceeds `GOVASSIST_GRADE_MAX_DISTANCE` (0.75) without
an LLM call; grade the rest in one batched call; always grade against the question, never against a
rewritten query; with no relevant chunk, return a fixed abstention without an answer call.

## Consequences

- Off-topic questions cost no grading or answer call (2-7 s each in the evaluation).
- The cap was chosen on the evaluation questions themselves (farthest relevant chunk 0.62, nearest
  off-topic chunk 0.79); a held-out set would be needed to confirm it.
- The `VectorIndex` port requires cosine distances, so another store must convert its scores.
