# 11. Citation-only answer verification, no LLM judge

Date: 2026-12-13

## Status

Accepted

## Context

Answers must be grounded in their sources. An LLM-judge prompt on `llama3.2:3b` said "no" to 8-9 of 9
calibration answers, correct abstentions included; a variant flagged supported statements.

## Decision

`verify_answer` is a deterministic check: the answer must name at least one of its sources (file or
document title), and every file it cites must be one the searches returned. An unsupported draft is
rewritten once with the reason; a second failure is returned with a visible note.

## Consequences

- Catches a missing or invented source, not a wrong statement about a real source.
- The evaluation has the same gap: no metric checks facts. A stronger local judge with Ragas'
  `Faithfulness` would close it.
