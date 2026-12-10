---
title: ADR-003 API Versioning
doc_type: adr
---

# ADR-003: API versioning in the URL path

Status: Accepted.

## Context

Public APIs changed without notice, and partner integrations broke.

## Decision

Public REST APIs carry a major version in the URL path, for example /v2/orders. Breaking changes need a new major version. Old versions are supported for twelve months after the successor is released.

## Consequences

Clients upgrade on their own schedule. We maintain two versions in parallel for a period, and the deprecation date must be published with every new version.
