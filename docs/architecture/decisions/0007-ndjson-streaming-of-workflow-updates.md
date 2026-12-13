# 7. Stream workflow updates as NDJSON over plain HTTP

Date: 2026-12-13

## Status

Accepted

## Context

The UI must show the agent's steps while it works. LangGraph yields one update per node.

## Decision

`POST /ask/stream` sends one JSON line per `workflow.stream()` update, then an `end` line or an `error`
line naming the failed node. No WebSockets or SSE.

## Consequences

- The UI reads the stream with `httpx`'s `iter_lines()`; its timeline code consumes the same events the
  workflow yields in-process.
- One local HTTP hop per question, milliseconds next to the LLM's seconds.
- A failure shows where the agent stopped ("Stopped at: <node>").
