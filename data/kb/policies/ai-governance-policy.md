---
title: AI Governance Policy
doc_type: policy
---

# AI Governance Policy

Policy owner: AI Governance Board. Applies to every use of machine-learning models and large language models (LLMs) in products and internal tools.

## Scope

The policy covers models we host ourselves and models offered by external providers through an API. It covers prompts, completions, embeddings, fine-tuning data and evaluation data.

## Rule AI-03: no customer data to third-party model APIs

Customer data, including customer PII, must not be sent to a third-party model API such as a hosted LLM service. Prompts that may contain customer data are served only by self-hosted models running in our EU infrastructure, see ADR-007 and ADR-012. Anonymised or synthetic data may be sent to a third-party API after review by the AI Governance Board.

## Rule AI-01: register every AI use case

Every AI use case is registered in the AI inventory before launch, with its owner, data classes, model, hosting region and intended purpose.

## Rule AI-02: human oversight

Answers that drive a customer-facing decision need a human review step. Assistants must show their sources so that reviewers can check the answer.

## Rule AI-04: logging and retention

Prompts and completions are logged through the LLM gateway described in ADR-015. Logs that may contain personal data follow the Data Retention Policy and stay in EU regions.

## Risk assessment

New AI use cases get a short risk assessment: data classes involved, model type (self-hosted or third-party API), hosting region and failure impact. A third-party model combined with customer data is rated high risk and is not approved.
