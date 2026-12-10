# Agentic RAG Engineering & AI Governance Assistant (PoC)

A Python/LangGraph Agentic RAG assistant over a small Engineering, Architecture & AI
Governance knowledge base: ADRs, runbooks, and security and AI-governance policies. It
decomposes a complex question into sub-tasks, researches each one through a reusable RAG
subgraph, runs a deterministic compliance-check tool, and answers with sources. A
Streamlit page shows every step. It is built for a ten-minute stakeholder demo at $0
running cost: a local open-source LLM through Ollama, with a deterministic dummy LLM as
the fallback.

![The completed demo: agent steps, answer, sources and the FAIL compliance badge](docs/demo.png)

The 10-minute walkthrough is in [docs/demo-script.md](docs/demo-script.md).

## Problem

Engineering decisions are spread across ADRs, incident runbooks and security and
AI-governance policies. A tech lead planning "a customer-data chatbot in a non-EU region
using a third-party model" has to find and read several of them, then work out by hand
whether the plan is allowed. Keyword search finds documents, not answers, and a plain
chatbot answers without saying where the answer came from.

This assistant gives one interface that:

- splits a multi-topic question into sub-tasks and researches each one separately;
- searches again when a sub-task finds nothing relevant, and says which parts it could
  not answer instead of guessing;
- cites the file and section behind every answer;
- returns a structured, repeatable PASS/FAIL compliance verdict, each rule cited to the
  policy it comes from.

Users are developers, tech leads and architects. The knowledge base is 19 self-written
Markdown documents in `data/kb/` (7 ADRs, 7 policies, 5 runbooks).

## Architecture

One Python package (`govassist/`), one deployable, one container. Streamlit, the
evaluation script and the load test all call the workflow in-process.

```mermaid
flowchart LR
    User([User]) --> UI[Streamlit chat :8501]
    Eval[eval.run_eval] --> WF
    Load[loadtest.run] --> WF
    UI --> WF[Main workflow StateGraph]
    WF --> RAG[[RAG subgraph: retrieve / grade / rewrite]]
    WF --> CC[Compliance tool + rules.yaml]
    RAG --> VS[(Chroma index, ./.chroma)]
    RAG --> LLM[LLM client]
    WF --> LLM
    LLM --> Oll[Ollama :11434]
    LLM -.fallback.-> Dummy[Dummy LLM]
    KB[/data/kb/*.md/] --> Ingest[ingest CLI] --> VS
```

### Main workflow

`govassist/workflow.py` is a LangGraph `StateGraph` with 6 nodes. The diagram below is
the output of `govassist.workflow.export_mermaid()` (dotted arrows are the conditional
edges out of `check_completeness`):

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	decompose(decompose)
	extract_compliance_params(extract_compliance_params)
	research_subtask(research_subtask)
	check_completeness(check_completeness)
	run_compliance_check(run_compliance_check)
	synthesize_answer(synthesize_answer)
	__end__([<p>__end__</p>]):::last
	__start__ --> decompose;
	check_completeness -.-> research_subtask;
	check_completeness -.-> run_compliance_check;
	check_completeness -.-> synthesize_answer;
	decompose --> extract_compliance_params;
	extract_compliance_params --> research_subtask;
	research_subtask --> check_completeness;
	run_compliance_check --> synthesize_answer;
	synthesize_answer --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

| Node | What it does |
|---|---|
| `decompose` | Asks the LLM for a JSON list of 1-4 sub-tasks; a parse or LLM error falls back to one sub-task, so a simple question stays simple. |
| `extract_compliance_params` | Extracts `data_type`, `hosting_region`, `model_type`; sets them only when all three are determinable. |
| `research_subtask` | Runs the RAG subgraph for the next pending sub-task. |
| `check_completeness` | Conditional edge: a sub-task with no relevant sources is searched once more with a broadened query (at most one extra search per sub-task), then the flow goes on to the compliance check, or straight to synthesis when there are no parameters. |
| `run_compliance_check` | Calls the compliance tool and logs the verdict as a step. |
| `synthesize_answer` | Writes the answer from the sub-task results and the verdict, lists unanswerable sub-tasks explicitly, and builds the de-duplicated sources. |

`workflow.run(question)` returns the final state; `workflow.stream(question)` yields one
LangGraph `stream_mode="updates"` event per node (the UI uses it to show steps live). The
state keys the UI, the evaluation and the load test read are `answer`, `steps`
(`{name, detail, status, duration}`), `sources` (`"file - section"` plus `doc_type`),
`timings` (seconds per stage and per LLM call kind) and `compliance_result`.

### RAG subgraph contract

`govassist.rag.graph.rag_graph` is a separately compiled LangGraph (`retrieve` ->
`grade_documents` -> `rewrite_query` loop, top-k 4, at most 2 rewrites). Its nodes are
not part of the 6 above, and it runs on its own:

- **Input:** `{"question": str}` only.
- **Output:** `documents` (relevant chunks: `text`, `metadata{source, doc_type, title,
  section}`, `distance`), `rewrites_used` (0-2), `steps` (`[{name, detail}]`) and
  `no_relevant_sources` (bool; when true `documents` is empty).
- **Grading:** in ollama mode the LLM answers yes/no per chunk; in dummy mode a chunk is
  relevant when its cosine distance is at most `DUMMY_RELEVANCE_MAX_DISTANCE` (0.60,
  tuned on the sample knowledge base).
- Try it: `python -m govassist.rag.graph "Which region may we host customer data in?"`

### Tools

1. **RAG retrieval**: the subgraph above, over a Chroma index of heading-aware chunks
   (500-800 characters, 80 overlap) embedded with `all-MiniLM-L6-v2`. Chunk metadata is
   `source, doc_type, title, section`.
2. **Compliance check**: `govassist.compliance.tool.check_compliance(data_type,
   hosting_region, model_type, scenario="planned_solution")`, a pure function wrapped as
   a LangChain `@tool`. It evaluates `govassist/compliance/rules.yaml` (data-only
   matchers, no `eval`) and returns `{status: pass|fail, results: [{rule_id, passed,
   explanation, source}]}`; each `source` is a knowledge-base file. An invalid or missing
   parameter returns `{error: "invalid_parameter", parameter, allowed_values}` instead of
   a verdict.

## Design decisions

- **One LLM abstraction with an automatic dummy fallback.** Every node calls
  `get_llm().invoke(prompt_kind, prompt)`. At start-up the client pings Ollama
  (`/api/tags`, 2 s) and checks that the model is pulled; if not, it logs a WARNING and
  uses a deterministic `DummyLLM`. The demo never fails on stage, and the tests,
  evaluation and load test run anywhere with no model.
- **RAG as a separate subgraph.** Retrieval, grading and bounded query rewriting are one
  reusable module with a two-key contract, so the main workflow only orchestrates and the
  subgraph can be tested and invoked on its own.
- **Bounded loops.** At most 2 rewrites inside the subgraph and 1 extra search per
  sub-task in the main workflow, so every run terminates without relying on LangGraph's
  recursion limit.
- **A deterministic compliance engine, not LLM judgement.** The verdict must be
  repeatable and citeable: the same parameters always give the same verdict, and each
  rule names the policy file it comes from. The LLM only extracts the parameters.
- **In-process, single deployable.** Chroma persisted to a local folder, no API server
  and no database server. Fewer moving parts for a PoC; the cost is that the load test
  shares one Chroma client and one LLM between threads.
- **Built-in timing.** A `timed(stage)` decorator wraps every node and the retrieval, and
  the LLM client records each call by kind. The UI shows the durations and the load test
  derives its bottleneck from the same numbers.
- **No runtime network calls** apart from the local Ollama: the embedding model is baked
  into the image, web fonts are not fetched (system fonts), Chroma and Streamlit
  telemetry are off in the container.

## Run

### With Docker (recommended)

Needs Docker only. The image bundles the code, the knowledge base and the embedding
model; the first start builds the index (about a minute), later starts reuse it.

```bash
docker build -t govassist .
docker run --rm -p 8501:8501 govassist
```

Open <http://localhost:8501> and click the **Demo** example in the sidebar.

The container looks for Ollama on the Docker host (`http://host.docker.internal:11434`).
If it cannot reach it, or the model is not pulled, the app uses the dummy LLM and the
sidebar shows the warning. To choose the dummy LLM explicitly:

```bash
docker run --rm -p 8501:8501 -e LLM_PROVIDER=dummy govassist
```

On Linux, add `--add-host=host.docker.internal:host-gateway` to reach an Ollama on the
host. To keep the index between runs, mount a volume:
`docker run --rm -p 8501:8501 -v govassist_index:/app/.chroma govassist`.

### With docker compose (optional)

`docker-compose.yml` runs the app, and behind the `llm` profile an Ollama container that
pulls the model on first start (about 2 GB):

```bash
# dummy LLM only (no model, instant start)
LLM_PROVIDER=dummy docker compose up -d --build

# Ollama in a container next to the app
docker compose --profile llm up -d --build

# Ollama already running on this machine
OLLAMA_BASE_URL=http://host.docker.internal:11434 docker compose up -d --build
```

The LLM mode is chosen when the app starts. With the `llm` profile the model may still be
downloading then; once `docker compose logs ollama-pull` shows it finished, run
`docker compose restart app` to switch from dummy to the local model.
`docker compose --profile llm down` stops everything and keeps the volumes.

### Locally (Python 3.11+)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m govassist.ingest               # builds ./.chroma from data/kb (idempotent)
streamlit run govassist/ui/app.py        # http://localhost:8501
```

Without Ollama, prefix the last command with `LLM_PROVIDER=dummy`.

Tests (dummy LLM, no network):

```bash
LLM_PROVIDER=dummy pytest -q
```

Evaluation and load test (they write the result files quoted below):

```bash
LLM_PROVIDER=dummy python -m eval.run_eval
LLM_PROVIDER=dummy python -m loadtest.run --queries 50 --concurrency 2
```

## LLM modes and trade-offs

One setting chooses the provider: `LLM_PROVIDER=ollama` (the default) or
`LLM_PROVIDER=dummy`. `LLM_MODEL` names the Ollama model (default `llama3.2:3b`) and
`OLLAMA_BASE_URL` its address (default `http://localhost:11434`; in the container
`http://host.docker.internal:11434`). If ollama is chosen but unreachable, the app falls
back to dummy with a WARNING in the log and a banner in the UI.

Install the local model (once):

```bash
# macOS: brew install ollama   ·   Linux: curl -fsSL https://ollama.com/install.sh | sh
ollama serve                    # skip if the Ollama app is already running
ollama pull llama3.2:3b         # about 2 GB
```

Then start the app with `LLM_PROVIDER=ollama` (or without the variable).

| | `LLM_PROVIDER=ollama` (`llama3.2:3b`) | `LLM_PROVIDER=dummy` |
|---|---|---|
| Answer quality | Real natural-language answers and decomposition; LLM relevance grading of each chunk. A 3B model can still miss details or phrase citations loosely. | Canned and deterministic: decomposition by keyword split, parameters by regex, the answer is a template of the retrieved chunks. Good enough to show the flow, not to read as advice. |
| Latency | CPU inference: roughly 10-60 s per question (several LLM calls per question; the first one also loads the model). The LLM calls dominate. | Milliseconds per question after the embedding model has loaded. |
| Needs | Ollama running, the model pulled, about 4 GB RAM free. | Nothing. |
| Cost, network | $0; only `localhost:11434`, no API key. | $0; no network. |
| Use for | The live demo. | Tests, evaluation, load test, and the on-stage fallback. |

The compliance verdict is identical in both modes: it never comes from the LLM.

## Evaluation results

`eval/questions.yaml` holds 15 questions: 6 single-topic, 6 multi-topic and 3
compliance. Each is run through `workflow.run` and scored 0-1: half for the fraction of
expected keywords found in the answer (case-insensitive), half for the fraction of
expected source files cited. A question that errors or gets no answer scores 0. Full
table: [eval/results.md](eval/results.md) (and `eval/results.csv`).

Committed run: **dummy LLM**, 15 questions, 0 errors.

| Category | Mean score |
|---|---|
| single-topic | 0.89 |
| multi-topic | 0.89 |
| compliance | 0.56 |
| **Overall** | **0.82** |

Interpretation: retrieval is the strong part. Every single-topic and multi-topic question
cited all its expected sources, so the decomposition and the RAG subgraph find the right
documents. Most lost points are keywords: the dummy answer is a template of retrieved
chunks, so it only contains an expected phrase when a retrieved chunk happens to. The
compliance questions score lowest; the weakest, Q14 ("Can we process customer data in
us-east with a self-hosted model?", 0.17), cited only `adr-007-self-hosted-models.md`
and missed the two data-residency documents its verdict rests on: retrieval followed the
"self-hosted model" wording of the question rather than the region. A real local
model should do better on both halves; it has not been measured yet.

## Load-test results

`python -m loadtest.run --queries 50 --concurrency 2`: 50 queries sampled with
replacement from the evaluation questions (seed 42), 2 worker threads calling
`workflow.run` in-process, 120 s per-query timeout. Full report:
[loadtest/report.md](loadtest/report.md) (and `loadtest/report.json`).

Committed run: **dummy LLM**, so the latency is not representative of a real model.

| Metric | Value |
|---|---|
| Total duration | 5.05 s |
| Successes / errors | 48 / 2 |
| Throughput | 9.50 successful queries/s |
| p50 latency | 0.013 s |
| p95 latency | 0.037 s |
| Max latency | 4.062 s |

Latency statistics are computed from the successful queries only. The 2 errors
(`KeyError`, `AttributeError`) were the first two concurrent queries racing on the
lazily created Chroma client and embedding model.

Main bottleneck: **Retrieval**, 0.184 s per query on average, 99% of the mean latency.
Nearly all of it is the one-off cold start: loading `all-MiniLM-L6-v2` and opening the
index cost about 4 s on the first queries, then each query takes milliseconds. With
`llama3.2:3b` on CPU the LLM calls are expected to dominate instead.

Optimization suggestions:

- **Load the embedding model and the Chroma client once, at start-up, behind a lock.** This removes the 4 s cold-start spike and the two race errors.
- **Cache query embeddings and search results per query text (an in-process LRU).** Demo traffic repeats a few questions, so a hit skips embedding and vector search; with a real model, cache the `grade` calls the same way and consider a smaller quantised model.

## Limitations

- Proof of concept: single user, no authentication, no HA or scaling. Keep port 8501 on
  localhost or behind a firewall.
- The committed evaluation and load-test numbers come from the dummy LLM. Ollama-mode
  quality and latency have not been measured.
- The load test found a cold-start race in the lazily created Chroma client and embedding
  model (2 errors in 50 queries); the fix is a planned follow-up, not in this PoC.
- The LLM mode is decided once, at start-up: an Ollama that becomes available later needs
  an app restart.
- The knowledge base is 19 sample documents; ingestion rebuilds the whole index (no
  incremental updates) and reads Markdown only (no PDF/OCR).
- The compliance rules cover three structured parameters (data type, hosting region,
  model type) and two scenarios; anything else in a question is not checked.
- No conversation memory: each question is answered on its own.
- The container image is CPU-only and not size- or security-hardened.

## Specification

Stories, designs and plans live in the software factory project `pwc` and are read
through the `software-factory` MCP server (see `INTEGRATION.md`).
