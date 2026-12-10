# Load-test report

- Generated: 2026-12-10 12:26 UTC
- LLM mode: dummy
- Queries: 50, sampled with replacement from `eval/questions.yaml` (seed 42)
- Concurrency: 2 worker thread(s), in-process `workflow.run`
- Per-query timeout: 120 s
- Note: produced with the dummy LLM. Its latency is not representative of a real local model, where the LLM calls dominate.

## Latency

| Metric | Value |
|---|---|
| Total duration | 5.05 s |
| Successes | 48 |
| Errors | 2 |
| Throughput | 9.50 successful queries/s |
| p50 latency | 0.013 s |
| p95 latency | 0.037 s |
| Max latency | 4.062 s |
| Mean latency | 0.186 s |

Latency statistics are computed from the successful queries only.

## Failures

| Error type | Count |
|---|---|
| AttributeError | 1 |
| KeyError | 1 |

- query #1 `KeyError`: './.chroma' (question: Which policies apply to external AI model providers, in the vendor rules and in AI governance?)
- query #2 `AttributeError`: 'RustBindingsAPI' object has no attribute 'bindings' (question: Which region may we host customer data in?)

## Time per stage

| Stage | Average per query | Share of mean latency |
|---|---|---|
| Decomposition | 0.000 s | 0% |
| Retrieval | 0.184 s | 99% |
| LLM calls | 0.000 s | 0% |
| Synthesis | 0.000 s | 0% |

Decomposition and synthesis are node times and include the LLM calls made inside them; LLM calls sums every LLM call of the run, so the shares overlap.

Main bottleneck: **Retrieval** (0.184 s per query, 99% of the mean latency).

## Optimization suggestions

<!-- suggestions:start (hand-written; kept when the report is regenerated) -->
- **Load the embedding model and the Chroma client once, at start-up, behind a lock.** Retrieval is the bottleneck here, and almost all of it is the cold start: the first queries pay ~4 s to load `all-MiniLM-L6-v2` and open the index (max latency 4.06 s against a p50 of 0.013 s). Both are created lazily in `govassist.ingest` without a lock, so the first two concurrent queries also raced on them and failed (`KeyError`, `AttributeError` above). An eager, locked initialisation (or one warm-up query before serving) removes both the latency spike and the two errors.
- **Cache query embeddings and search results per query text (an in-process LRU).** Each run embeds one query per sub-task (1-4), and the demo traffic repeats the same few questions (50 queries drawn from 15). A cache hit skips the embedding and the vector search entirely. With a real local model the LLM calls will dominate instead; there, the same idea applies to `grade` calls (cache per chunk and query), and a smaller quantised model is the next lever.
<!-- suggestions:end -->
