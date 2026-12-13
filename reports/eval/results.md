# Evaluation results

- Generated: 2026-12-12 15:26 UTC
- LLM model: qwen3.5:9b
- Questions: 19 (`benchmarks/eval/questions.yaml`)
- Metrics: `benchmarks/eval/scorers.py`. Each value is the mean over the questions the metric applies to; a failed run scores 0.
- Failed runs: none

## Summary

| category     |   context recall |   context precision |   semantic similarity |   verdict correct |   abstention correct |   completed |   seconds |   llm calls |
|:-------------|-----------------:|--------------------:|----------------------:|------------------:|---------------------:|------------:|----------:|------------:|
| all          |             1.00 |                0.78 |                  0.78 |              1.00 |                 1.00 |        1.00 |     25.80 |        3.58 |
| single-topic |             1.00 |                0.81 |                  0.81 |              –    |                 1.00 |        1.00 |     16.54 |        3.00 |
| multi-topic  |             1.00 |                0.94 |                  0.79 |              –    |                 1.00 |        1.00 |     26.34 |        4.00 |
| compliance   |             1.00 |                0.50 |                  0.71 |              1.00 |                 1.00 |        1.00 |     55.37 |        5.25 |
| out-of-scope |             –    |                –    |                  –    |              –    |                 1.00 |        1.00 |      3.81 |        1.67 |

## Per question

| id   | category     |   context recall |   context precision |   semantic similarity |   verdict correct |   abstention correct |   completed |   seconds |   llm calls |
|:-----|:-------------|-----------------:|--------------------:|----------------------:|------------------:|---------------------:|------------:|----------:|------------:|
| Q01  | single-topic |             1.00 |                1.00 |                  0.81 |              –    |                 1.00 |        1.00 |     25.67 |        3.00 |
| Q02  | single-topic |             1.00 |                1.00 |                  0.79 |              –    |                 1.00 |        1.00 |      8.89 |        3.00 |
| Q03  | single-topic |             1.00 |                0.33 |                  0.86 |              –    |                 1.00 |        1.00 |     16.29 |        3.00 |
| Q04  | single-topic |             1.00 |                1.00 |                  0.62 |              –    |                 1.00 |        1.00 |     22.88 |        3.00 |
| Q05  | single-topic |             1.00 |                1.00 |                  0.88 |              –    |                 1.00 |        1.00 |     12.76 |        3.00 |
| Q06  | single-topic |             1.00 |                0.50 |                  0.92 |              –    |                 1.00 |        1.00 |     12.75 |        3.00 |
| Q07  | multi-topic  |             1.00 |                1.00 |                  0.79 |              –    |                 1.00 |        1.00 |     20.97 |        4.00 |
| Q08  | multi-topic  |             1.00 |                1.00 |                  0.79 |              –    |                 1.00 |        1.00 |     34.06 |        4.00 |
| Q09  | multi-topic  |             1.00 |                0.67 |                  0.80 |              –    |                 1.00 |        1.00 |     23.72 |        4.00 |
| Q10  | multi-topic  |             1.00 |                1.00 |                  0.83 |              –    |                 1.00 |        1.00 |     35.04 |        4.00 |
| Q11  | multi-topic  |             1.00 |                1.00 |                  0.75 |              –    |                 1.00 |        1.00 |     24.68 |        4.00 |
| Q12  | multi-topic  |             1.00 |                1.00 |                  0.78 |              –    |                 1.00 |        1.00 |     19.56 |        4.00 |
| Q13  | compliance   |             1.00 |                0.43 |                  0.70 |              1.00 |                 1.00 |        1.00 |     80.72 |        6.00 |
| Q14  | compliance   |             1.00 |                0.40 |                  0.81 |              1.00 |                 1.00 |        1.00 |     38.71 |        5.00 |
| Q15  | compliance   |             1.00 |                0.50 |                  0.61 |              1.00 |                 1.00 |        1.00 |     53.47 |        5.00 |
| Q16  | compliance   |             1.00 |                0.67 |                  0.73 |              1.00 |                 1.00 |        1.00 |     48.58 |        5.00 |
| Q17  | out-of-scope |             –    |                –    |                  –    |              –    |                 1.00 |        1.00 |      6.99 |        3.00 |
| Q18  | out-of-scope |             –    |                –    |                  –    |              –    |                 1.00 |        1.00 |      2.75 |        1.00 |
| Q19  | out-of-scope |             –    |                –    |                  –    |              –    |                 1.00 |        1.00 |      1.71 |        1.00 |
