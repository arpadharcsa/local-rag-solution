# 8. Module-level seams instead of dependency injection

Date: 2026-12-13

## Status

Accepted

## Context

The graph nodes need the LLM, the two tools and the settings. Tests must replace the LLM so they run
offline.

## Decision

The nodes reach each collaborator through one module-level seam (`get_llm()`, `search_tool`,
`compliance_tool`, `get_settings()`) and depend on its interface (`BaseLLM`). Pure logic takes its inputs
as arguments (`check_compliance(workload, rules)`, `grade(llm, ...)`). Tests replace the seams.

## Consequences

- No closure or runtime context around every node; the graph code stays plain.
- The dependencies are implicit; a second deployment variant (another provider per request, another
  index) would justify passing them into the graph builder.
