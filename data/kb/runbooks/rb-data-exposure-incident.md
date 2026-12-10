---
title: Runbook - Customer Data Exposure Incident
doc_type: runbook
---

# Runbook: Customer data exposure incident

Use this runbook when customer data may have been exposed, for example sent to an external AI provider, stored in a non-EU region or published by mistake. It is a SEV1 incident under the Incident Response Policy.

## First 15 minutes

Declare a SEV1 and name an incident commander. Stop the data flow: disable the feature flag, revoke the API key or block the endpoint at the LLM gateway. Preserve evidence: do not delete logs.

## Assess

Find out which data classes, how many customers, which region and which third party were involved. Check the gateway logs described in ADR-015 for the affected time window.

## Notify

Inform the Data Protection Officer within one hour. If customer PII is affected, the regulator notification deadline is 72 hours from awareness. Ask the vendor to delete the data and to confirm in writing.

## Recover and review

Move the workload to an EU region or to a self-hosted model as required by the Data Residency Policy and ADR-007. Hold a blameless review within five working days.
