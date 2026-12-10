# Evaluation results

- Generated: 2026-12-10 18:05 UTC
- LLM mode: dummy
- Questions: 19 (0 with an error)
- Score per in-scope question: 0.5 x expected keywords found in the answer + 0.5 x expected sources cited (case-insensitive, deterministic)
- Score per out-of-scope question: 1 when the answer cites nothing and says it could not answer, else 0
- By category: single-topic 0.94, multi-topic 0.92, compliance 1.00, out-of-scope 1.00

**Overall score: 0.96**

## Summary

| Metric | Value |
|---|---|
| Answer score, in-scope questions (16) | 0.95 |
| Compliance verdict correct (status and failed rules) | 4/4 |
| Out-of-scope questions abstained | 3/3 |
| False abstentions on in-scope questions | 0/16 |
| Answers the workflow's own check found supported | 19/19 |
| Mean seconds per question | 0.04 |
| Max seconds per question | 0.28 |

## Per question

| ID | Category | Keywords | Sources | Score | Verdict | Abstained | Seconds | Error |
|---|---|---|---|---|---|---|---|---|
| Q01 | single-topic | 1.00 | 1.00 | 1.00 |  | no | 0.3 |  |
| Q02 | single-topic | 1.00 | 1.00 | 1.00 |  | no | 0.0 |  |
| Q03 | single-topic | 1.00 | 1.00 | 1.00 |  | no | 0.0 |  |
| Q04 | single-topic | 0.33 | 1.00 | 0.67 |  | no | 0.0 |  |
| Q05 | single-topic | 1.00 | 1.00 | 1.00 |  | no | 0.0 |  |
| Q06 | single-topic | 1.00 | 1.00 | 1.00 |  | no | 0.0 |  |
| Q07 | multi-topic | 0.67 | 1.00 | 0.83 |  | no | 0.0 |  |
| Q08 | multi-topic | 1.00 | 1.00 | 1.00 |  | no | 0.0 |  |
| Q09 | multi-topic | 1.00 | 1.00 | 1.00 |  | no | 0.0 |  |
| Q10 | multi-topic | 1.00 | 1.00 | 1.00 |  | no | 0.0 |  |
| Q11 | multi-topic | 0.67 | 1.00 | 0.83 |  | no | 0.0 |  |
| Q12 | multi-topic | 0.67 | 1.00 | 0.83 |  | no | 0.0 |  |
| Q13 | compliance | 1.00 | 1.00 | 1.00 | fail (ok) | no | 0.1 |  |
| Q14 | compliance | 1.00 | 1.00 | 1.00 | fail (ok) | no | 0.0 |  |
| Q15 | compliance | 1.00 | 1.00 | 1.00 | pass (ok) | no | 0.0 |  |
| Q16 | compliance | 1.00 | 1.00 | 1.00 | pass (ok) | no | 0.0 |  |
| Q17 | out-of-scope | – | – | 1.00 |  | yes | 0.1 |  |
| Q18 | out-of-scope | – | – | 1.00 |  | yes | 0.1 |  |
| Q19 | out-of-scope | – | – | 1.00 |  | yes | 0.1 |  |

## Retrieval only (one node: the RAG subgraph)

Each in-scope question as asked, without decomposition. *Search*: plain top-k vector search. *RAG subgraph*: search + relevance grading + up to 2 query rewrites; its output is what the workflow cites. *Workflow recall*: the expected files the full workflow cited (decomposition, extra searches). Recall and precision are over expected KB files; precision is a lower bound, since files outside the expected set may be relevant too.

| Category | Questions | Search hit@k | Search recall@k | Search MRR | RAG subgraph recall | RAG subgraph precision | RAG subgraph empty | Rewrites per query | Workflow recall |
|---|---|---|---|---|---|---|---|---|---|
| single-topic | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 0.67 | 0.00 | 0.00 | 1.00 |
| multi-topic | 6 | 1.00 | 0.83 | 1.00 | 0.83 | 0.92 | 0.00 | 0.00 | 1.00 |
| compliance | 4 | 0.50 | 0.33 | 0.50 | 0.33 | 0.38 | 0.00 | 0.00 | 1.00 |
| **all** | 16 | 0.88 | 0.77 | 0.88 | 0.77 | 0.69 | 0.00 | 0.00 | 1.00 |
