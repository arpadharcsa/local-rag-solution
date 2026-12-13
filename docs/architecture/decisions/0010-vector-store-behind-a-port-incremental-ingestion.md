# 10. Vector store behind a port, incremental ingestion

Date: 2026-12-13

## Status

Accepted

## Context

A real deployment would add documents, formats and storages, and might change the vector store or the
chunking. Re-embedding everything on each run would not scale.

## Decision

Write the ingestion as stages behind small ports (`DocumentSource`, a loader per suffix, `Chunker`,
`VectorIndex`), wired in one composition root (`pipeline.ingest`), with the vector store picked in one
place (`store.open_vector_index`). Use LangChain's indexing API with a record manager for incremental
updates; store an index version (pipeline, embedding model, chunker) and rebuild when it changes.

## Consequences

- A new format, storage, chunker or vector store is one implementation plus one wiring line.
- Re-runs embed only new chunks and delete those of changed and removed files.
- Files are streamed, so memory holds about one embedding batch.
- The record manager adds a SQLite file (`records.sqlite`) to the index folder.
