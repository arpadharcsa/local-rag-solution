---
title: Access Control Policy
doc_type: policy
---

# Access Control Policy

Policy owner: Security Engineering.

## Role-based access

Access to systems and data is granted by role through the identity provider. Individual grants outside a role need a ticket and an expiry date.

## Production access

Production access is limited to the on-call engineers and the platform team. It is time-boxed, approved by a second person and fully logged. Customer data is never copied to a laptop.

## Reviews

Managers review the access of their teams every quarter. Platform Security removes access that was not confirmed.

## Service accounts

Service accounts have one owner, one purpose and short-lived credentials. Their secrets are rotated as described in ADR-009.
