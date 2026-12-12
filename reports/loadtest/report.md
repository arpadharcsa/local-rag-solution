# Load-test report

- Generated: 2026-12-12 07:45 UTC
- LLM model: llama3.2:3b
- Queries: 100, sampled with replacement from `benchmarks/eval/questions.yaml` (seed 42)
- Concurrency: 2 worker thread(s), in-process `workflow.run`
- Per-query timeout: 300 s
- Warm-up: the embedding model and the index were loaded before timing started (5.12 s, not part of any query's latency)

## Latency

| Metric | Value |
|---|---|
| Total duration | 563.28 s |
| Successes | 100 |
| Errors | 0 |
| Throughput | 0.18 successful queries/s |
| p50 latency | 11.618 s |
| p95 latency | 21.901 s |
| p99 latency | 26.284 s |
| Max latency | 29.687 s |
| Mean latency | 11.257 s |

Latency statistics are computed from the successful queries only.

## Failures

None.

## Time per kind of call

| Call | Calls per query | Seconds per query | Seconds per call | Share of mean latency |
|---|---|---|---|---|
| LLM: `answer` | 0.9 | 8.458 s | 9.722 s | 75% |
| LLM: `grade_batch` | 1.8 | 1.843 s | 1.007 s | 16% |
| LLM: `decompose` | 1.0 | 1.291 s | 1.291 s | 11% |
| LLM: `extract_params` | 0.2 | 0.348 s | 1.833 s | 3% |
| Retrieval (search) | 2.9 | 0.335 s | 0.118 s | 3% |
| LLM: `rewrite` | 0.1 | 0.075 s | 0.629 s | 1% |

Sub-tasks are researched in parallel and their calls are added up here, so the shares can exceed 100% in total.

Sub-tasks per query: 1.99; searches per query: 2.85.

Main bottleneck: **LLM: `answer`** (8.458 s per query, 75% of the mean latency).

## Optimization suggestions

<!-- suggestions:start (hand-written; kept when the report is regenerated) -->
- **Done: fewer LLM calls, and let Ollama decode in parallel.** The latest step skips `extract_params` when the question does not mention all three parameters: 1.0 → 0.2 calls per query, mean latency 12.6 → 11.3 s, throughput 0.159 → 0.178 q/s (+12%). Earlier steps: batch grading, the distance gate, the LLM-free abstention, a tighter decompose prompt and `OLLAMA_NUM_PARALLEL=4`. All measurements are in `reports/loadtest/history.md`.
- **Next: stream the answer and cache it.** The `answer` call is 75% of the mean latency. Streaming its tokens into the UI cuts the perceived wait to the first words; a cache keyed on the normalised question and the index version skips the whole run for repeated demo questions. Beyond that, a larger GPU or a smaller quantisation is the lever.
<!-- suggestions:end -->
