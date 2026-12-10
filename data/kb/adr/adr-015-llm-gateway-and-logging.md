---
title: ADR-015 LLM Gateway and Prompt Logging
doc_type: adr
---

# ADR-015: All LLM calls go through the LLM gateway

Status: Accepted. Deciders: AI Governance Board.

## Context

Teams called model endpoints directly. We could not see which data was sent to which model, or enforce the AI Governance Policy.

## Decision

Every LLM call passes through the internal LLM gateway. The gateway authenticates the caller, blocks third-party endpoints for workloads tagged as processing customer data, logs prompts and completions for 30 days in an EU region and applies rate limits.

## Consequences

One place to enforce rules AI-03 and AI-04 and to switch model providers. The gateway is a critical dependency and is operated with high availability.
