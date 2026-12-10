# Load-test report

- Generated: 2026-12-10 18:05 UTC
- LLM mode: dummy
- Queries: 50, sampled with replacement from `eval/questions.yaml` (seed 42)
- Concurrency: 2 worker thread(s), in-process `workflow.run`
- Per-query timeout: 120 s
- Warm-up: the embedding model and the index were loaded before timing started (3.27 s, not part of any query's latency)
- Note: produced with the dummy LLM. Its latency is not representative of a real local model, where the LLM calls dominate.

## Latency

| Metric | Value |
|---|---|
| Total duration | 1.09 s |
| Successes | 50 |
| Errors | 0 |
| Throughput | 45.95 successful queries/s |
| p50 latency | 0.016 s |
| p95 latency | 0.134 s |
| p99 latency | 0.297 s |
| Max latency | 0.297 s |
| Mean latency | 0.043 s |

Latency statistics are computed from the successful queries only.

## Failures

None.

## Time per stage

| Stage | Average per query | Share of mean latency |
|---|---|---|
| Decomposition | 0.000 s | 0% |
| Retrieval | 0.032 s | 75% |
| LLM calls | 0.000 s | 0% |
| Synthesis | 0.000 s | 0% |

Decomposition and synthesis are node times and include the LLM calls made inside them; LLM calls sums every LLM call of the run, so the shares overlap.

## LLM calls by kind

| Kind | Calls per query | Seconds per query | Seconds per call | Share of mean latency |
|---|---|---|---|---|
| extract_params | 1.0 | 0.000 s | 0.000 s | 0% |
| decompose | 1.0 | 0.000 s | 0.000 s | 0% |
| answer | 0.9 | 0.000 s | 0.000 s | 0% |
| rewrite | 0.4 | 0.000 s | 0.000 s | 0% |

Sub-tasks per query: 1.32; searches per query: 2.78.

Main bottleneck: **Retrieval** (0.032 s per query, 75% of the mean latency).

## Optimization suggestions

<!-- suggestions:start (hand-written; kept when the report is regenerated) -->
- **Done: load the embedding model and the Chroma client once, behind a lock, and warm up before serving.** The first run of this report (48/2, max 4.06 s) found that both were created lazily in `govassist.ingest` without a lock: the first concurrent queries raced on Chroma's first initialisation and failed (`KeyError: './.chroma'`, `AttributeError: 'RustBindingsAPI' object has no attribute 'bindings'`), and the first queries paid ~4 s of cold start. Creation is now serialised behind a lock (double-checked), and `ingest.warm_up()` runs before timing (and once at Streamlit start-up). Result: 50/50 successes, max latency 4.06 s -> 0.41 s, mean 0.186 s -> 0.056 s; a 200-query run at concurrency 4 also had 0 errors.
- **Next: cache query embeddings and search results per query text (an in-process LRU).** Each run embeds one query per sub-task (1-4), and the demo traffic repeats the same few questions (50 queries drawn from 15). A cache hit skips the embedding and the vector search entirely. With a real local model the LLM calls will dominate instead; there, the same idea applies to `grade` calls (cache per chunk and query), and grading all retrieved chunks in one LLM call plus a smaller quantised model are the next levers.
<!-- suggestions:end -->
