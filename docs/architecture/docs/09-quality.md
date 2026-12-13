# Quality: evaluation and load test

Both are benchmarks, not tests: they need the real model. The committed results are in `reports/`, and
the repository README quotes them in full. A packaging test checks that the README's numbers match the
committed reports.

## Functional evaluation

```bash
uv run python -m benchmarks.eval.run_eval              # reports/eval/results.md, results.csv
uv run python -m benchmarks.eval.run_eval --ablation   # reports/eval/ablation.md
```

**The question set.** `benchmarks/eval/questions.yaml` holds 19 questions, validated on load:

- 6 single-topic;
- 6 multi-topic;
- 4 compliance, with the expected verdict and failed rules;
- 3 out-of-scope, where the assistant must say it could not answer.

Each question runs through the whole workflow (`workflow.run`) as one MLflow run, with the trace of every
step and LLM call (`.mlflow/`, browsable in the `mlflow` compose service).

**Metrics** (`benchmarks/eval/scorers.py`; none of them calls an LLM):

| Metric | Measures | Questions |
|---|---|---|
| Context recall (Ragas, ID-based) | share of the expected KB files among the answer's sources | in-scope |
| Context precision (Ragas, ID-based) | share of the answer's source files that are expected (a lower bound) | in-scope |
| Semantic similarity (Ragas) | cosine similarity of the answer and a reference answer | in-scope |
| Verdict correct | PASS/FAIL and exactly the expected failed rules | compliance |
| Abstention correct | says "could not answer" and cites nothing, for out-of-scope questions only | all |

**Committed run** (`qwen3.5:9b`, Apple M4, 19 questions, 0 failed):

| | all | single-topic | multi-topic | compliance |
|---|---|---|---|---|
| Context recall | 1.00 | 1.00 | 1.00 | 1.00 |
| Context precision | 0.78 | 0.81 | 0.94 | 0.50 |
| Semantic similarity | 0.78 | 0.81 | 0.79 | 0.71 |
| Verdict correct | 1.00 | – | – | 1.00 |
| Abstention correct | 1.00 | 1.00 | 1.00 | 1.00 |
| Seconds per question | 25.80 | 16.54 | 26.34 | 55.37 |

**Conclusions:**

- **Retrieval finds the right documents.** The workflow cites every expected file. Compliance precision
  is low (0.50) because the workflow adds a document for every evaluated rule, and only the main ones are
  expected.
- **Decomposition and tool-driven retrieval carry the gain** (see the ablation in the Introduction).
- **Semantic similarity does not check facts.** "30 days" changed to "60 days" still scores 0.99. It also
  drops as answers get longer, so it shows a change between two versions of one workflow but does not
  rank different workflows.
- **No small local model judged faithfulness reliably**, so `verify_answer` is a citation check and no
  metric checks facts. See the decision "Citation-only answer verification".

## Load test

```bash
uv run locust        # needs the API on :8000; settings in [tool.locust] in pyproject.toml
```

**Setup.** 100 questions are sampled with replacement from the evaluation set (seed 42) and sent to
`POST /ask` by 2 concurrent users with no pause. The locustfile also logs every LLM call and search inside
a request as its own row, from the `timings` and `call_counts` the API returns. Those rows reveal the
bottleneck.

**Committed run** (`qwen3.5:9b`, `OLLAMA_NUM_PARALLEL=4`, Apple M4):

- 100 requests, 0 failures, 0.05 requests/s;
- latency: mean 38.2 s, p50 34.0 s, p95 88.0 s, max 103.4 s.

| Call | Calls / question | Seconds / question | Share of mean latency |
|---|---|---|---|
| LLM `answer` | 0.8 | 18.58 | 49% |
| LLM `grade_batch` | 1.4 | 10.41 | 27% |
| LLM `decompose` | 1.0 | 9.89 | 26% |
| LLM `request_compliance_check` | 0.2 | 2.22 | 6% |
| search `retrieval` | 2.3 | 0.42 | 1% |
| LLM `rewrite` | 0.1 | 0.18 | 0.5% |

Sub-tasks run in parallel and their calls are added up, so the shares exceed 100%.

**Bottleneck: LLM decoding, above all the `answer` call.** Retrieval is 1% of the latency, so a faster
index would not be noticed. Ollama decodes on one GPU: with `OLLAMA_NUM_PARALLEL=4`, 4 concurrent users
got 27% more throughput (measured with `llama3.2:3b`), not 4×.

**Optimisations:**

1. **Done: fewer LLM calls.** The steps were batch grading, the distance gate, the LLM-free abstention, a
   tighter decompose prompt, and skipping the compliance call when the question cannot have all three
   parameters (1.0 → 0.2 calls per question, +12% throughput). Every measurement is in
   `reports/loadtest/history.md`.
2. **Next: stream and cache the answer.** Streaming the `answer` tokens into the UI cuts the perceived wait
   to the first words. A cache keyed on the normalised question and the index version skips repeated demo
   questions entirely.
