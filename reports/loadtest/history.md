# Load-test history

Earlier measurements and the optimisations they led to. The current numbers are in
[report.html](report.html) and [report_stats.csv](report_stats.csv). All runs: `llama3.2:3b` on Ollama, Apple M4 (24 GB), queries sampled
from `benchmarks/eval/questions.yaml` with seed 42.

Compare runs only within one section: code, machine load and report format changed between them.

## 2026-12-12: from in-process calls to Locust over HTTP

The load test now sends HTTP requests to the API with Locust. Every section below was measured with the
earlier script, which called `workflow.run` in-process. Its last run and the first Locust run, on the same
workflow code and with the same 100 questions, at concurrency 2 and `OLLAMA_NUM_PARALLEL=4`:

| | In-process script | Locust, `POST /ask` |
|---|---|---|
| Mean latency | 11.3 s | 12.1 s |
| p50 | 11.6 s | 12 s |
| p95 | 21.9 s | 29 s |
| Max | 29.7 s | 34.7 s |
| Throughput | 0.178 q/s | 0.165 q/s |
| Errors | 0 | 0 |
| LLM calls / query | 4.0 | 4.0 |
| `answer` s / query | 8.46 | 8.94 |

Both runs made the same number of calls of each kind. The difference is one run each, about half an hour apart, and
most of it is time inside the LLM calls, so it does not measure the cost of HTTP.

## 2026-12-12: skip `extract_params` when the question cannot have all three parameters

Two runs back to back on the same code, 100 queries, concurrency 2, `OLLAMA_NUM_PARALLEL=4`. For
"always call" the old behaviour was patched back in: the LLM is called even when the
wording check has already decided that the compliance check will be skipped.

| | Always call | Skip (current) |
|---|---|---|
| `extract_params` calls / query | 1.0 | 0.2 |
| `extract_params` s / query | 1.71 | 0.35 |
| LLM calls / query | 4.8 | 4.0 |
| Mean latency | 12.6 s | 11.3 s |
| p50 | 12.3 s | 11.6 s |
| p95 | 23.9 s | 21.9 s |
| Throughput | 0.159 q/s | 0.178 q/s |
| Errors | 0 | 0 |

The skipped call never changed an answer: its result was discarded in exactly these cases.

## 2026-12-10: batch grading, distance gate, tighter decomposition, parallel decoding

The raw reports of these runs were not kept, except the "After" run at concurrency 2 with
100 queries (the report committed before 2026-12-12). "Before" is the code before the four changes.

| Code | `OLLAMA_NUM_PARALLEL` | Concurrency | Queries | Errors | Throughput (q/s) | p50 | p95 | p99 | Max | LLM calls / query |
|---|---|---|---|---|---|---|---|---|---|---|
| Before | 1 | 1 | 50 | 0 | 0.079 | 13.0 s | 22.1 s | 22.9 s | 22.9 s | 16.1 |
| Before | 1 | 2 | 100 | 0 | 0.081 | 19.8 s | 40.7 s | 117.4 s | 155.1 s | 19.4 |
| Before | 1 | 4 | 50 | 0 | 0.092 | 41.9 s | 63.7 s | 66.5 s | 66.5 s | 16.1 |
| After | 1 | 1 | 50 | 0 | 0.120 | 7.6 s | 16.2 s | 21.1 s | 21.1 s | 5.1 |
| After | 1 | 4 | 50 | 0 | 0.139 | 26.2 s | 52.2 s | 57.8 s | 57.8 s | 5.1 |
| After | 4 | 1 | 50 | 0 | 0.133 | 7.0 s | 15.8 s | 16.0 s | 16.0 s | 5.1 |
| After | 4 | 2 | 100 | 0 | 0.178 | 10.1 s | 22.6 s | 24.4 s | 25.7 s | 5.0 |
| After | 4 | 4 | 50 | 0 | 0.176 | 20.2 s | 48.1 s | 50.3 s | 50.3 s | 5.1 |

Where a query's time went (concurrency 1, `OLLAMA_NUM_PARALLEL=1`):

| LLM call kind | Before: calls / query | Before: s / query | After: calls / query | After: s / query |
|---|---|---|---|---|
| `answer` | 1.00 | 7.27 | 0.90 | 5.29 |
| `grade` | 13.04 | 3.13 | 0.06 | 0.01 |
| `extract_params` | 1.00 | 0.98 | 1.00 | 0.97 |
| `grade_batch` | – | – | 1.94 | 1.83 |
| `decompose` | 1.00 | 1.04 | 1.00 | 0.77 |
| `rewrite` | 0.06 | 0.09 | 0.24 | 0.13 |

Effect of the two grading changes:

| Grading (concurrency 1, `OLLAMA_NUM_PARALLEL=4`, 50 queries) | Grading calls / query | Grading s / query | Mean latency | p50 |
|---|---|---|---|---|
| One call per chunk, no distance gate | 9.4 | 3.59 s | 9.5 s | 9.5 s |
| One call per chunk, distance gate | 7.7 | 3.22 s | 9.0 s | 7.9 s |
| One call per search (batch), distance gate: the default | 2.0 | 1.30 s | 7.5 s | 7.0 s |

What these runs showed:

- Relevance grading was the most frequent call, 13 per query, one per retrieved chunk. One
  call per search and the distance gate (no call for chunks far from the question) cut it
  from 3.6 to 1.3 s per query.
- A decompose prompt that no longer splits simple questions (3.2 → 1.9 sub-tasks per query) cut
  the rest: 16.1 → 5.1 LLM calls per query.
- With `OLLAMA_NUM_PARALLEL=1`, throughput barely moved from 1 to 4 concurrent users (0.120 →
  0.139 q/s) while the median latency more than tripled: requests queue inside Ollama. With 4
  parallel sequences, one user gained 11% and 4 users 27% (0.139 → 0.176 q/s).
