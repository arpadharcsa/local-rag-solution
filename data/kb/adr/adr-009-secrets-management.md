---
title: ADR-009 Secrets Management
doc_type: adr
---

# ADR-009: Central secrets manager with automatic rotation

Status: Accepted.

## Context

Secrets were found in repositories and in container images. Rotation was manual and often skipped.

## Decision

All secrets live in the central secrets manager. Applications read them at start-up through short-lived tokens. Database credentials rotate every 30 days and API keys every 90 days.

## Consequences

A leaked secret has a short lifetime. Applications must tolerate a credential change without a restart. See the secret rotation runbook.
