# 6. Three deployables from one uv workspace

Date: 2026-12-13

## Status

Accepted

## Context

Ingestion, the backend and the frontend change for different reasons and need different dependencies:
the UI needs neither torch nor Chroma. The brief requires a Dockerfile and favours compose for
multi-component solutions.

## Decision

One uv workspace with four packages (`core`, `ingest`, `api`, `ui`) and one `uv.lock`; one Dockerfile with
a target per deployable; compose runs ingestion as a one-shot job before the API, and the UI once the API
is healthy.

## Consequences

- The UI image is a fraction of the backend's, and holds no backend code (a packaging test checks it).
- The index is written once, before the API starts, not by whichever server starts first.
- Every image and the CI install exactly the same versions; one repository, one test run.
