---
title: Data Residency Policy
doc_type: policy
---

# Data Residency Policy

Policy owner: Head of Platform Security. Applies to every service, pipeline and AI workload operated by Engineering.

## Purpose

This policy defines where company and customer data may be stored and processed. It exists to meet our contractual commitments to European customers and the data-protection law that applies to them.

## Rule DR-01: customer PII stays in the EU

Customer personal data (customer PII) is hosted only in EU regions. The approved regions are eu-west and eu-central. Customer PII must not be stored, cached, logged or processed in us-east, ap-south or any other non-EU region, not even temporarily and not even in backups or analytics copies.

## Allowed regions by data class

Public data may be hosted in any approved region. Internal data may be hosted in eu-west, eu-central and us-east. Customer PII may be hosted in eu-west and eu-central only. The default hosting region for new workloads is eu-west, see ADR-012.

## Cross-border transfers

A transfer of customer PII outside the EU needs a written exception approved by the Data Protection Officer and the Head of Platform Security. Exceptions expire after twelve months. A request to host customer data in a non-EU region is a transfer and follows this process, so it is declined by default.

## Third-party processors

A vendor that processes customer PII is a third-party processor. Its processing locations must also be EU-only. See the Third-Party Vendor Policy and the AI Governance Policy rule AI-03 for the extra rules on external AI model providers.

## Evidence and audit

Each team keeps an up-to-date record of the hosting region of every data store. Platform Security reviews the records every quarter and reports deviations to the DPO.
