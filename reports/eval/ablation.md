# Ablation

- Generated: 2026-12-10 17:15 UTC
- LLM model: llama3.2:3b
- Questions: 19 (`benchmarks/eval/questions.yaml`), scored as in `reports/eval/results.md`
- Switches: `GOVASSIST_DECOMPOSE`, `GOVASSIST_MAX_REWRITES`, `GOVASSIST_EXTRA_SEARCH`, `GOVASSIST_RULE_EVIDENCE`, `GOVASSIST_VERIFY_ANSWER` (see `packages/core/src/govassist/core/config.py`); the compliance tool runs in every configuration

| Configuration | In-scope score | Single-topic | Multi-topic | Compliance | Workflow recall | Out-of-scope abstained | False abstentions | Mean s / question | LLM calls / question | Errors |
|---|---|---|---|---|---|---|---|---|---|---|
| Full agentic workflow | 0.83 | 0.93 | 0.69 | 0.90 | 1.00 | 3/3 | 0/16 | 7.66 | 4.9 | 0 |
| No decomposition | 0.79 | 0.90 | 0.67 | 0.81 | 0.92 | 3/3 | 0/16 | 6.28 | 3.2 | 0 |
| No corrective retrieval (no rewrites, no extra search) | 0.82 | 0.93 | 0.69 | 0.85 | 1.00 | 3/3 | 0/16 | 7.27 | 4.5 | 0 |
| No rule evidence | 0.79 | 0.93 | 0.69 | 0.73 | 0.92 | 3/3 | 0/16 | 8.15 | 5.0 | 0 |
| No answer verification | 0.82 | 0.93 | 0.69 | 0.85 | 1.00 | 3/3 | 0/16 | 7.55 | 4.9 | 0 |
| Plain RAG: retrieve, grade, answer (all of the above off) | 0.70 | 0.90 | 0.67 | 0.44 | 0.77 | 3/3 | 0/16 | 5.10 | 2.7 | 0 |
