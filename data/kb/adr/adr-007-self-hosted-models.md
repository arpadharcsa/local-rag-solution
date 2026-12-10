---
title: ADR-007 Self-Hosted Models for Customer Data
doc_type: adr
---

# ADR-007: Self-hosted models for workloads that touch customer data

Status: Accepted. Deciders: AI Governance Board, Platform Architecture.

## Context

Teams want to add LLM features such as chatbots and summarisation. Third-party model APIs are fast to adopt, but prompts leave our infrastructure and may contain customer data. This conflicts with the Data Residency Policy and with rule AI-03 of the AI Governance Policy.

## Decision

Workloads that process customer data use open-source models that we host ourselves in EU regions. Third-party model APIs may be used only for public or anonymised data.

## Consequences

We operate model servers and accept lower raw quality than the largest hosted models. In exchange we keep control of data location, logging and cost. Teams that want a hosted model for customer data need a written exception.

## Alternatives considered

Hosted LLM API with a data-processing agreement: rejected because processing locations cannot be guaranteed to be EU-only. Redacting prompts before sending them: rejected as unreliable for free text.
