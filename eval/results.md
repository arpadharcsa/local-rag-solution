# Evaluation results

- Generated: 2026-12-10 17:01 UTC
- LLM model: llama3.2:3b
- Questions: 19 (0 with an error)
- Score per in-scope question: 0.5 x expected keywords found in the answer + 0.5 x expected sources cited (case-insensitive, deterministic)
- Score per out-of-scope question: 1 when the answer cites nothing and says it could not answer, else 0
- By category: single-topic 0.93, multi-topic 0.69, compliance 0.90, out-of-scope 1.00

**Overall score: 0.86**

## Summary

| Metric | Value |
|---|---|
| Answer score, in-scope questions (16) | 0.83 |
| Compliance verdict correct (status and failed rules) | 4/4 |
| Out-of-scope questions abstained | 3/3 |
| False abstentions on in-scope questions | 0/16 |
| Answers the workflow's own check found supported | 19/19 |
| Mean seconds per question | 7.87 |
| Max seconds per question | 21.06 |

## Per question

| ID | Category | Keywords | Sources | Score | Verdict | Abstained | Seconds | Error |
|---|---|---|---|---|---|---|---|---|
| Q01 | single-topic | 1.00 | 1.00 | 1.00 |  | no | 4.6 |  |
| Q02 | single-topic | 0.67 | 1.00 | 0.83 |  | no | 6.9 |  |
| Q03 | single-topic | 1.00 | 1.00 | 1.00 |  | no | 8.5 |  |
| Q04 | single-topic | 1.00 | 1.00 | 1.00 |  | no | 11.6 |  |
| Q05 | single-topic | 1.00 | 1.00 | 1.00 |  | no | 10.8 |  |
| Q06 | single-topic | 0.50 | 1.00 | 0.75 |  | no | 2.8 |  |
| Q07 | multi-topic | 1.00 | 1.00 | 1.00 |  | no | 8.9 |  |
| Q08 | multi-topic | 0.67 | 1.00 | 0.83 |  | no | 10.8 |  |
| Q09 | multi-topic | 0.00 | 1.00 | 0.50 |  | no | 4.1 |  |
| Q10 | multi-topic | 0.67 | 1.00 | 0.83 |  | no | 12.1 |  |
| Q11 | multi-topic | 0.00 | 1.00 | 0.50 |  | no | 7.0 |  |
| Q12 | multi-topic | 0.00 | 1.00 | 0.50 |  | no | 5.1 |  |
| Q13 | compliance | 1.00 | 1.00 | 1.00 | fail (ok) | no | 21.1 |  |
| Q14 | compliance | 1.00 | 1.00 | 1.00 | fail (ok) | no | 8.5 |  |
| Q15 | compliance | 0.67 | 1.00 | 0.83 | pass (ok) | no | 8.5 |  |
| Q16 | compliance | 0.50 | 1.00 | 0.75 | pass (ok) | no | 8.4 |  |
| Q17 | out-of-scope | – | – | 1.00 |  | yes | 5.9 |  |
| Q18 | out-of-scope | – | – | 1.00 |  | yes | 2.5 |  |
| Q19 | out-of-scope | – | – | 1.00 |  | yes | 1.4 |  |

## Retrieval only (one node: the RAG subgraph)

Each in-scope question as asked, without decomposition. *Search*: plain top-k vector search. *RAG subgraph*: search + relevance grading + up to 2 query rewrites; its output is what the workflow cites. *Workflow recall*: the expected files the full workflow cited (decomposition, extra searches). Recall and precision are over expected KB files; precision is a lower bound, since files outside the expected set may be relevant too.

| Category | Questions | Search hit@k | Search recall@k | Search MRR | RAG subgraph recall | RAG subgraph precision | RAG subgraph empty | Rewrites per query | Workflow recall |
|---|---|---|---|---|---|---|---|---|---|
| single-topic | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 0.69 | 0.00 | 0.00 | 1.00 |
| multi-topic | 6 | 1.00 | 0.83 | 1.00 | 0.83 | 0.94 | 0.00 | 0.00 | 1.00 |
| compliance | 4 | 0.50 | 0.33 | 0.50 | 0.33 | 0.50 | 0.00 | 0.00 | 1.00 |
| **all** | 16 | 0.88 | 0.77 | 0.88 | 0.77 | 0.74 | 0.00 | 0.00 | 1.00 |
