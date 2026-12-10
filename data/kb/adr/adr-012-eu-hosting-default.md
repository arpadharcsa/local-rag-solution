---
title: ADR-012 EU Hosting by Default
doc_type: adr
---

# ADR-012: EU hosting by default

Status: Accepted. Deciders: Platform Architecture, Data Protection Officer.

## Context

Most customers are in Europe and their contracts require EU data residency. Teams kept choosing regions ad hoc, and some stores of customer data ended up in us-east.

## Decision

The default hosting region for all new workloads is eu-west, with eu-central as the secondary region. Infrastructure templates set the region and block other regions for data classes that need EU residency. A workload that needs a non-EU region must ask for an exception under the Data Residency Policy.

## Consequences

Some managed services are not available in the EU regions on day one, and teams may have to wait or choose another service. Latency to users outside Europe is higher. Compliance checks become simple because the answer for customer data is always an EU region.
