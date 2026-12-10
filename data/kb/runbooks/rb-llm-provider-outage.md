---
title: Runbook - LLM Provider Outage
doc_type: runbook
---

# Runbook: LLM provider or model server outage

## Symptoms

The LLM gateway reports a rising error rate or timeouts for a model. Assistants answer slowly or return errors.

## Steps

Check the model server health dashboard. Restart the model pods if they are unhealthy. If the cause is a provider outage, switch the route in the gateway to the approved fallback model. Workloads with customer data must fail over only to another self-hosted model.

## After the incident

Record the outage in the incident log and review the capacity of the model servers.
