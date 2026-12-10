---
title: ADR-001 Event-Driven Service Communication
doc_type: adr
---

# ADR-001: Event-driven communication between services

Status: Accepted.

## Context

Synchronous calls between services created long call chains and cascading failures during peak load.

## Decision

Services publish domain events to the message broker and consume the events they need. Synchronous HTTP calls are allowed only for queries that need an immediate answer.

## Consequences

Services are loosely coupled and can fail independently. Debugging needs distributed tracing, and consumers must handle duplicate events and out-of-order delivery.
