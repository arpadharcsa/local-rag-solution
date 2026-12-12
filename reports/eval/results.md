# Evaluation results

- Generated: 2026-12-12 08:44 UTC
- LLM model: llama3.2:3b
- Questions: 19 (`benchmarks/eval/questions.yaml`)
- Metrics: `benchmarks/eval/scorers.py`. Each value is the mean over the questions the metric applies to; a failed run scores 0.
- Failed runs: none

## Summary

| category     |   context recall |   context precision |   semantic similarity |   verdict correct |   abstention correct |   completed |   seconds |   llm calls |
|:-------------|-----------------:|--------------------:|----------------------:|------------------:|---------------------:|------------:|----------:|------------:|
| all          |             0.97 |                0.67 |                  0.75 |              1.00 |                 1.00 |        1.00 |      7.83 |        3.95 |
| single-topic |             1.00 |                0.61 |                  0.76 |              –    |                 1.00 |        1.00 |      7.57 |        4.00 |
| multi-topic  |             1.00 |                0.89 |                  0.78 |              –    |                 1.00 |        1.00 |      8.49 |        4.17 |
| compliance   |             0.88 |                0.42 |                  0.71 |              1.00 |                 1.00 |        1.00 |     11.76 |        4.75 |
| out-of-scope |             –    |                –    |                  –    |              –    |                 1.00 |        1.00 |      1.77 |        2.33 |

## Per question

| id   | category     |   context recall |   context precision |   semantic similarity |   verdict correct |   abstention correct |   completed |   seconds |   llm calls |
|:-----|:-------------|-----------------:|--------------------:|----------------------:|------------------:|---------------------:|------------:|----------:|------------:|
| Q01  | single-topic |             1.00 |                0.50 |                  0.78 |              –    |                 1.00 |        1.00 |      4.77 |        3.00 |
| Q02  | single-topic |             1.00 |                0.33 |                  0.74 |              –    |                 1.00 |        1.00 |      7.20 |        4.00 |
| Q03  | single-topic |             1.00 |                0.33 |                  0.78 |              –    |                 1.00 |        1.00 |      8.02 |        3.00 |
| Q04  | single-topic |             1.00 |                1.00 |                  0.61 |              –    |                 1.00 |        1.00 |     12.16 |        5.00 |
| Q05  | single-topic |             1.00 |                1.00 |                  0.75 |              –    |                 1.00 |        1.00 |     11.07 |        6.00 |
| Q06  | single-topic |             1.00 |                0.50 |                  0.90 |              –    |                 1.00 |        1.00 |      2.22 |        3.00 |
| Q07  | multi-topic  |             1.00 |                1.00 |                  0.82 |              –    |                 1.00 |        1.00 |      8.33 |        4.00 |
| Q08  | multi-topic  |             1.00 |                0.67 |                  0.71 |              –    |                 1.00 |        1.00 |     10.53 |        4.00 |
| Q09  | multi-topic  |             1.00 |                0.67 |                  0.78 |              –    |                 1.00 |        1.00 |      9.80 |        5.00 |
| Q10  | multi-topic  |             1.00 |                1.00 |                  0.81 |              –    |                 1.00 |        1.00 |     11.97 |        4.00 |
| Q11  | multi-topic  |             1.00 |                1.00 |                  0.79 |              –    |                 1.00 |        1.00 |      5.67 |        4.00 |
| Q12  | multi-topic  |             1.00 |                1.00 |                  0.75 |              –    |                 1.00 |        1.00 |      4.60 |        4.00 |
| Q13  | compliance   |             1.00 |                0.43 |                  0.63 |              1.00 |                 1.00 |        1.00 |     17.43 |        6.00 |
| Q14  | compliance   |             1.00 |                0.40 |                  0.83 |              1.00 |                 1.00 |        1.00 |      8.89 |        4.00 |
| Q15  | compliance   |             1.00 |                0.50 |                  0.63 |              1.00 |                 1.00 |        1.00 |     10.76 |        5.00 |
| Q16  | compliance   |             0.50 |                0.33 |                  0.73 |              1.00 |                 1.00 |        1.00 |      9.97 |        4.00 |
| Q17  | out-of-scope |             –    |                –    |                  –    |              –    |                 1.00 |        1.00 |      2.84 |        5.00 |
| Q18  | out-of-scope |             –    |                –    |                  –    |              –    |                 1.00 |        1.00 |      1.92 |        1.00 |
| Q19  | out-of-scope |             –    |                –    |                  –    |              –    |                 1.00 |        1.00 |      0.55 |        1.00 |
