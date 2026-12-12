# Ablation

- Generated: 2026-12-12 07:25 UTC
- LLM model: llama3.2:3b
- Questions: 19 (`benchmarks/eval/questions.yaml`), scored as in `reports/eval/results.md`
- Switches: `GOVASSIST_DECOMPOSE`, `GOVASSIST_MAX_REWRITES`, `GOVASSIST_RULE_EVIDENCE`, `GOVASSIST_VERIFY_ANSWER` (see `packages/core/src/govassist/core/config.py`); the compliance tool runs in every configuration

| Configuration | In-scope score | Single-topic | Multi-topic | Compliance | Workflow recall | Out-of-scope abstained | False abstentions | Mean s / question | LLM calls / question | Errors |
|---|---|---|---|---|---|---|---|---|---|---|
| Full agentic workflow | 0.86 | 0.93 | 0.78 | 0.88 | 0.97 | 3/3 | 0/16 | 7.35 | 3.9 | 0 |
| No decomposition | 0.78 | 0.90 | 0.67 | 0.75 | 0.89 | 3/3 | 0/16 | 5.36 | 2.2 | 0 |
| No query rewrites | 0.86 | 0.93 | 0.78 | 0.88 | 0.97 | 3/3 | 0/16 | 7.28 | 3.8 | 0 |
| No rule evidence | 0.82 | 0.93 | 0.78 | 0.73 | 0.92 | 3/3 | 0/16 | 7.75 | 4.1 | 0 |
| No answer verification | 0.83 | 0.93 | 0.69 | 0.88 | 0.97 | 3/3 | 0/16 | 7.04 | 3.9 | 0 |
| Plain RAG: retrieve, grade, answer (all of the above off) | 0.70 | 0.90 | 0.67 | 0.44 | 0.77 | 3/3 | 0/16 | 4.51 | 1.9 | 0 |
