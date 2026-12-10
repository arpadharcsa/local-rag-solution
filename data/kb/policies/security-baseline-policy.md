---
title: Security Baseline Policy
doc_type: policy
---

# Security Baseline Policy

Policy owner: Security Engineering. These controls are the minimum for every production workload.

## Rule SEC-01: encryption

Data is encrypted in transit with TLS 1.2 or newer and at rest with provider-managed keys. Customer PII is encrypted with keys held in the EU region where the data lives.

## Rule SEC-02: no customer data in logs or prompts sent outside our control

Sensitive data must not leave systems that we control. Customer data must not be written to third-party logging, analytics or AI services. Workloads that call an external AI provider with customer data violate this rule and must be redesigned to use a self-hosted model.

## Rule SEC-03: secrets management

Secrets are stored in the secrets manager, never in source code, images or chat tools. Rotation follows ADR-009 and the secret rotation runbook.

## Rule SEC-04: least privilege

Access is granted by role, reviewed every quarter and removed on role change. See the Access Control Policy.

## Rule SEC-05: vulnerability handling

Critical vulnerabilities are patched within seven days and high ones within thirty days.

## Incidents

A suspected exposure of customer data is a security incident. Follow the Incident Response Policy and the data exposure incident runbook.
