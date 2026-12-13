# 1. Local open-source LLM served by Ollama

Date: 2026-12-13

## Status

Accepted

## Context

The brief excludes paid APIs and asks for an open-source model that fits local resources. The workflow
needs a model that supports tool calling (the compliance check is a tool call) and structured output
(sub-tasks and relevance verdicts are JSON lists). The demo runs on one laptop (Apple M4, 24 GB).

## Decision

Serve the model with Ollama and reach it only through `get_llm()` (`govassist.api.llm`), which returns a
`BaseLLM`. The default model is `qwen3.5:9b`, chosen after comparing seven tool-calling models on the same
56 tool-call questions and 19 evaluation questions (`reports/eval/models.md`). It is the only one that
gets both setups and general questions nearly always right. Structured calls use Ollama's JSON-schema
constraint, and `reasoning=False` stops the model from spending its output limit on thinking.

## Consequences

- $0 running cost; no API key; the only network call is to `localhost:11434` (or the compose service).
- Answers take about 23 s (median) per question natively; in compose on a Mac (no GPU) a simple question
  takes about a minute. `GOVASSIST_LLM_MODEL=qwen3.5:4b` trades a little tool-call accuracy for about 30%
  speed.
- The prompts are tuned to this model; changing the model or a prompt means rerunning the evaluation.
- A new provider is a new `BaseLLM` implementation behind `get_llm()`.
