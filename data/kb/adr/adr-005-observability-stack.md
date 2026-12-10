---
title: ADR-005 Observability Stack
doc_type: adr
---

# ADR-005: Standard observability stack

Status: Accepted.

## Context

Every team had its own logging and metrics tools, which made on-call work slow.

## Decision

All services emit structured JSON logs, Prometheus metrics and OpenTelemetry traces. Dashboards and alerts live in the shared monitoring platform. Logs never contain customer PII.

## Consequences

On-call engineers find the same signals in every service. Teams need to adopt the common libraries and drop custom tools.
