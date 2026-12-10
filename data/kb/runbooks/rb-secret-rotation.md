---
title: Runbook - Secret Rotation
doc_type: runbook
---

# Runbook: Emergency secret rotation

## When to use

A secret was committed to a repository, pasted in a chat or found in logs.

## Steps

Treat the secret as compromised. Create a new version in the secrets manager, deploy the consumers, then revoke the old version. Check the access logs for use of the old secret.

## Prevention

Secret scanning runs on every commit. Regular rotation is described in ADR-009 and the Security Baseline Policy rule SEC-03.
