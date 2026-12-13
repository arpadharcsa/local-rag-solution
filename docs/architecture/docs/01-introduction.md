# Introduction

GovAssist is a proof of concept: an **agentic RAG assistant** over a small Engineering, Architecture and
AI-Governance knowledge base (ADRs, incident runbooks, security and AI-governance policies). It splits a
question into sub-tasks, researches each one through a reusable RAG subgraph, runs a deterministic
compliance check when the question describes a concrete setup, and answers with sources. A Streamlit page
shows every step while it happens. Everything runs locally on an open-source model served by Ollama, at
$0 running cost.

This documentation describes the implementation as it is in the repository (`packages/`). The diagrams
come from the C4 model in `docs/architecture/workspace.dsl`. The repository `README.md` holds the run
guide and the full benchmark tables; `reports/` holds the committed benchmark results.

## The problem

Engineering decisions are spread across ADRs, runbooks and policies. A plan that breaks one of them, for
example customer data sent to a third-party model outside the EU, is expensive to undo once it is built,
and the rule it breaks is often in a document the plan's author never opened.

## The user need

A developer, tech lead or architect who plans *"a customer-data chatbot in a non-EU region using a
third-party model"* wants to know, before building it, whether the plan is allowed and which documents say
so. Today they find and read several documents and work it out by hand. Keyword search finds documents, not
answers, and a plain chatbot answers without saying where the answer came from.

## Why agentic RAG

One such question needs several searches, a rule check, and a search that depends on the result of that
check. A fixed retrieve-then-answer pipeline does none of these. Each agentic step exists for one failure
of plain RAG, and the ablation (`reports/eval/ablation.md`, with `qwen3.5:9b`) measures it:

| Plain RAG failure | Agentic step | Effect when the step is switched off |
|---|---|---|
| One search over a multi-topic question finds chunks for whichever topic dominates | `decompose` + parallel `research_subtask` | context recall 1.00 → 0.85; multi-topic questions 1.00 → 0.75 |
| A compliance answer cites what the question mentions, not the policies the verdict rests on | compliance tool + `collect_rule_evidence` | compliance questions' recall 1.00 → 0.79 |
| The answer names no source, or cites a file no search returned | `verify_answer` | no change: every draft passed the check |
| A weak search result is answered anyway | relevance grading, query rewrites, explicit "could not answer" | rewrites off: no change |
| All of the above | plain RAG: retrieve, grade, answer | recall 1.00 → 0.74; compliance questions 1.00 → 0.33 |

## Scope

- 19 self-written Markdown documents in `data/kb/` (7 ADRs, 7 policies, 5 runbooks). The documents and
  the company they describe are fictional.
- One user at a time, no authentication, no conversation memory.
- Three deployables (ingestion job, API, UI) from one uv workspace, containerised with one Dockerfile
  and a compose file.
