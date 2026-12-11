# Ablation

- Generated: 2026-12-10 18:05 UTC
- LLM mode: dummy
- Questions: 19 (`eval/questions.yaml`), scored as in `eval/results.md`
- Switches: `DECOMPOSE`, `MAX_REWRITES`, `EXTRA_SEARCH`, `RULE_EVIDENCE`, `VERIFY_ANSWER` (see `packages/core/src/govassist/core/config.py`); the compliance tool runs in every configuration

| Configuration | In-scope score | Single-topic | Multi-topic | Compliance | Workflow recall | Out-of-scope abstained | False abstentions | Mean s / question | LLM calls / question | Errors |
|---|---|---|---|---|---|---|---|---|---|---|
| Full agentic workflow | 0.95 | 0.94 | 0.92 | 1.00 | 1.00 | 3/3 | 0/16 | 0.03 | 3.5 | 0 |
| No decomposition | 0.88 | 0.94 | 0.75 | 0.96 | 0.92 | 3/3 | 0/16 | 0.02 | 2.5 | 0 |
| No corrective retrieval (no rewrites, no extra search) | 0.95 | 0.94 | 0.92 | 1.00 | 1.00 | 3/3 | 0/16 | 0.01 | 2.8 | 0 |
| No rule evidence | 0.84 | 0.94 | 0.92 | 0.56 | 0.85 | 3/3 | 0/16 | 0.02 | 3.6 | 0 |
| No answer verification | 0.95 | 0.94 | 0.92 | 1.00 | 1.00 | 3/3 | 0/16 | 0.02 | 3.5 | 0 |
| Plain RAG: retrieve, grade, answer (all of the above off) | 0.77 | 0.94 | 0.75 | 0.52 | 0.77 | 3/3 | 0/16 | 0.01 | 1.8 | 0 |
