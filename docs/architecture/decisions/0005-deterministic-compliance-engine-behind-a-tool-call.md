# 5. Deterministic compliance engine behind a tool call

Date: 2026-12-13

## Status

Accepted

## Context

The core use case is "is this plan allowed?". The verdict must be repeatable and citeable, and a small
LLM's judgement is neither. The brief also asks for at least one tool that is not retrieval.

## Decision

Make the check plain code: `check_compliance(workload, rules)`, a pure function over a typed `Workload`
and allow-list rules read from `data/rules/compliance-rules.yaml` (validated with pydantic at start-up,
fail closed). Expose it as the LangChain tool `check_compliance`; the LLM decides whether to call it and
with which arguments. The workflow validates the arguments and accepts a parameter only when the question
states it.

## Consequences

- The same arguments always give the same verdict, and each rule names the policy file it comes from.
- The verdict is only as good as the arguments the model picks; the evaluation checks the verdicts, and
  the "Agent steps" panel shows the arguments used.
- Rules are governance content, kept beside the knowledge base they cite; editing them needs no code
  change (rebuild the API image in compose).
- The rules cover three parameters and two scenarios; anything else in a question is not checked.
