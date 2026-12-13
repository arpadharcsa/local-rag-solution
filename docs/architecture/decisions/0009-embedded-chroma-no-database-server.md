# 9. Embedded Chroma, no database server

Date: 2026-12-13

## Status

Accepted

## Context

The knowledge base is small (19 documents, a few hundred chunks) and the PoC serves one user.

## Decision

Persist Chroma to a folder (`.chroma`, the volume `chroma_data` in compose), opened with one cached
`PersistentClient` per folder (thread-safe creation).

## Consequences

- Fewer moving parts: no server to run, secure or wait for.
- Concurrent requests share one Chroma client and one LLM; there is no horizontal scaling.
- Retrieval is 1% of the latency in the load test, so the index is not the bottleneck.
