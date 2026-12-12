# Ablation

- Generated: 2026-12-12 08:41 UTC
- LLM model: llama3.2:3b
- Questions: 19 (`benchmarks/eval/questions.yaml`)
- Metrics: `benchmarks/eval/scorers.py`. Each value is the mean over the questions the metric applies to; a failed run scores 0.
- Failed runs: none

## Summary

| configuration                    |   context recall |   context precision |   semantic similarity |   verdict correct |   abstention correct |   completed |   seconds |   llm calls |
|:---------------------------------|-----------------:|--------------------:|----------------------:|------------------:|---------------------:|------------:|----------:|------------:|
| Full agentic workflow            |             0.97 |                0.67 |                  0.75 |              1.00 |                 1.00 |        1.00 |      7.43 |        3.95 |
| No decomposition                 |             0.89 |                0.68 |                  0.79 |              1.00 |                 1.00 |        1.00 |      6.18 |        2.16 |
| No query rewrites                |             0.97 |                0.67 |                  0.75 |              1.00 |                 1.00 |        1.00 |      7.36 |        3.79 |
| No rule evidence                 |             0.92 |                0.69 |                  0.76 |              1.00 |                 1.00 |        1.00 |      7.85 |        4.05 |
| No answer verification           |             0.97 |                0.67 |                  0.75 |              1.00 |                 1.00 |        1.00 |      7.40 |        3.89 |
| Plain RAG (all of the above off) |             0.77 |                0.70 |                  0.78 |              1.00 |                 1.00 |        1.00 |      4.95 |        1.95 |

## Context recall by category

| configuration                    |   single-topic |   multi-topic |   compliance |
|:---------------------------------|---------------:|--------------:|-------------:|
| Full agentic workflow            |           1.00 |          1.00 |         0.88 |
| No decomposition                 |           1.00 |          0.83 |         0.79 |
| No query rewrites                |           1.00 |          1.00 |         0.88 |
| No rule evidence                 |           1.00 |          1.00 |         0.67 |
| No answer verification           |           1.00 |          1.00 |         0.88 |
| Plain RAG (all of the above off) |           1.00 |          0.83 |         0.33 |

## Semantic similarity by category

| configuration                    |   single-topic |   multi-topic |   compliance |
|:---------------------------------|---------------:|--------------:|-------------:|
| Full agentic workflow            |           0.76 |          0.78 |         0.71 |
| No decomposition                 |           0.79 |          0.80 |         0.77 |
| No query rewrites                |           0.76 |          0.78 |         0.71 |
| No rule evidence                 |           0.76 |          0.78 |         0.74 |
| No answer verification           |           0.76 |          0.77 |         0.71 |
| Plain RAG (all of the above off) |           0.79 |          0.81 |         0.74 |
