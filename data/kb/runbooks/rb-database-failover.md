---
title: Runbook - Database Failover
doc_type: runbook
---

# Runbook: Primary database failover

## When to use

The primary database is unreachable for more than two minutes, or replication lag is above 60 seconds and growing.

## Steps

Confirm the failure from two monitoring sources. Promote the replica in the same region using the platform CLI. Update the connection alias and restart the connection pools. Verify writes with the health-check endpoint.

## Follow-up

Rebuild a new replica, check the backups of the old primary and write a short incident note. Never fail over across regions for customer data without approval, see the Data Residency Policy.
