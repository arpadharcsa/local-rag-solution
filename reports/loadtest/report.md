# Load-test report

- Generated: 2026-12-10 17:24 UTC
- LLM model: llama3.2:3b
- Queries: 100, sampled with replacement from `benchmarks/eval/questions.yaml` (seed 42)
- Concurrency: 2 worker thread(s), in-process `workflow.run`
- Per-query timeout: 300 s
- Warm-up: the embedding model and the index were loaded before timing started (5.09 s, not part of any query's latency)

## Latency

| Metric | Value |
|---|---|
| Total duration | 561.58 s |
| Successes | 100 |
| Errors | 0 |
| Throughput | 0.18 successful queries/s |
| p50 latency | 10.067 s |
| p95 latency | 22.649 s |
| p99 latency | 24.425 s |
| Max latency | 25.715 s |
| Mean latency | 11.207 s |

Latency statistics are computed from the successful queries only.

## Failures

None.

## Time per stage

| Stage | Average per query | Share of mean latency |
|---|---|---|
| Decomposition | 1.203 s | 11% |
| Retrieval | 0.149 s | 1% |
| LLM calls | 11.965 s | 107% |
| Synthesis | 7.439 s | 66% |

Decomposition and synthesis are node times and include the LLM calls made inside them; LLM calls sums every LLM call of the run, so the shares overlap.

## LLM calls by kind

| Kind | Calls per query | Seconds per query | Seconds per call | Share of mean latency |
|---|---|---|---|---|
| answer | 0.8 | 7.439 s | 8.856 s | 66% |
| grade_batch | 1.9 | 1.721 s | 0.911 s | 15% |
| extract_params | 1.0 | 1.408 s | 1.408 s | 13% |
| decompose | 1.0 | 1.203 s | 1.203 s | 11% |
| rewrite | 0.2 | 0.181 s | 0.754 s | 2% |
| grade | 0.1 | 0.013 s | 0.212 s | 0% |

Sub-tasks per query: 1.99; searches per query: 3.30.

Main bottleneck: **LLM calls** (11.965 s per query, 107% of the mean latency).

## Optimization suggestions

<!-- suggestions:start (hand-written; kept when the report is regenerated) -->
- **Done: cut the LLM calls and let Ollama decode in parallel.** Batch grading, the distance gate, the LLM-free abstention and the tighter decompose prompt, plus `OLLAMA_NUM_PARALLEL=4` (set in `docker-compose.yml`). At concurrency 2 over 100 queries: throughput 0.081 → 0.178 q/s (2.2x), median 19.8 → 10.1 s, p99 117.4 → 24.4 s, 0 errors.
- **Next: stream the answer and cache it.** Streaming `answer` tokens into the UI cuts the perceived wait to the first words (the 5.3 s is generation); a cache keyed on the normalised question and the index version skips the whole run for repeated demo questions. Beyond that, a larger GPU or a smaller quantisation is the lever.
<!-- suggestions:end -->
