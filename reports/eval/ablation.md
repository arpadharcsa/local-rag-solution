# Ablation

- Generated: 2026-12-12 16:07 UTC
- LLM model: qwen3.5:9b
- Questions: 19 (`benchmarks/eval/questions.yaml`)
- Metrics: `benchmarks/eval/scorers.py`. Each value is the mean over the questions the metric applies to; a failed run scores 0.
- Failed runs: none

## Summary

| configuration                    |   context recall |   context precision |   semantic similarity |   verdict correct |   abstention correct |   completed |   seconds |   llm calls |
|:---------------------------------|-----------------:|--------------------:|----------------------:|------------------:|---------------------:|------------:|----------:|------------:|
| Full agentic workflow            |             1.00 |                0.78 |                  0.78 |              1.00 |                 1.00 |        1.00 |     21.34 |        3.58 |
| No decomposition                 |             0.85 |                0.79 |                  0.79 |              1.00 |                 1.00 |        1.00 |     17.28 |        2.00 |
| No query rewrites                |             1.00 |                0.78 |                  0.78 |              1.00 |                 1.00 |        1.00 |     24.87 |        3.53 |
| No rule evidence                 |             0.95 |                0.78 |                  0.79 |              1.00 |                 1.00 |        1.00 |     26.30 |        3.68 |
| No answer verification           |             1.00 |                0.78 |                  0.78 |              1.00 |                 1.00 |        1.00 |     22.89 |        3.58 |
| Plain RAG (all of the above off) |             0.74 |                0.80 |                  0.78 |              1.00 |                 1.00 |        1.00 |     15.16 |        1.95 |

## Context recall by category

| configuration                    |   single-topic |   multi-topic |   compliance |
|:---------------------------------|---------------:|--------------:|-------------:|
| Full agentic workflow            |           1.00 |          1.00 |         1.00 |
| No decomposition                 |           1.00 |          0.75 |         0.79 |
| No query rewrites                |           1.00 |          1.00 |         1.00 |
| No rule evidence                 |           1.00 |          1.00 |         0.79 |
| No answer verification           |           1.00 |          1.00 |         1.00 |
| Plain RAG (all of the above off) |           1.00 |          0.75 |         0.33 |

## Semantic similarity by category

| configuration                    |   single-topic |   multi-topic |   compliance |
|:---------------------------------|---------------:|--------------:|-------------:|
| Full agentic workflow            |           0.81 |          0.79 |         0.71 |
| No decomposition                 |           0.81 |          0.80 |         0.75 |
| No query rewrites                |           0.81 |          0.79 |         0.71 |
| No rule evidence                 |           0.81 |          0.79 |         0.73 |
| No answer verification           |           0.81 |          0.79 |         0.71 |
| Plain RAG (all of the above off) |           0.81 |          0.80 |         0.72 |
