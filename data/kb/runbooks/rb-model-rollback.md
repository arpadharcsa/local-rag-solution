---
title: Runbook - Model Rollback
doc_type: runbook
---

# Runbook: Roll back a model or prompt release

## When to use

Quality dropped after a new model version or prompt change, for example more wrong answers, missing sources or higher latency.

## Steps

Identify the last good release in the model registry. Re-point the gateway route to it. Confirm with the evaluation set that quality is restored. Freeze further releases until the cause is found.

## Follow-up

Add the failing questions to the evaluation set so that the regression is caught next time.
