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

### Why agentic RAG, not plain RAG

A plain retrieve-then-answer pipeline fails this problem in specific ways, and each
agentic step exists for one of them. The ablation runs the 19 evaluation questions with
one step switched off at a time (`python -m eval.ablation`;
[eval/ablation.ollama.md](eval/ablation.ollama.md) with `llama3.2:3b`,
[eval/ablation.md](eval/ablation.md) with the dummy LLM):

| Plain RAG failure | Agentic step | Switched off, `llama3.2:3b` | Switched off, dummy |
|---|---|---|---|
| One search over a multi-topic question returns chunks for whichever topic dominates the embedding | `decompose` + one parallel `research_subtask` per sub-task | workflow recall 1.00 → 0.92; in-scope score 0.83 → 0.79 | multi-topic score 0.92 → 0.75 |
| A compliance answer cites what the question mentions, not the policies the verdict rests on | deterministic compliance tool + `collect_rule_evidence` | compliance score 0.90 → 0.73 | compliance score 1.00 → 0.56 |
| A weak search result is answered anyway | relevance grading, query rewrites, an extra broadened search, explicit "could not answer" | 0.83 → 0.82: too small to mean anything on 16 questions | no change: the dummy grader cannot profit from a rewrite |
| The answer cites a file no search returned | `verify_answer` (citation check; rewrite once) | 0.83 → 0.82: likewise | no change |
| All of the above off | retrieve, grade, answer | in-scope score 0.83 → 0.70, compliance 0.90 → 0.44; 2.7 instead of 4.9 LLM calls, 5.1 instead of 7.7 s per question | in-scope score 0.95 → 0.77 |

Decomposition and tool-driven retrieval carry the measurable gain. The corrective loop
and the answer check change little on this knowledge base: with the 3B grader most
first searches already find something, and the check mostly confirms answers. Both cost
little (no extra LLM call unless they fire), and they decide what happens on the
questions that go wrong, so they stay on.

## Architecture

A [uv](https://docs.astral.sh/uv/) workspace: four packages under `packages/`, three
deployables. Ingestion is a job that writes the index, the API owns the agent and reads
the index, and the Streamlit UI only talks HTTP to the API. The evaluation script and the
load test call the workflow in-process.

| Package (`packages/…`) | Module | Contents | Depends on |
|---|---|---|---|
| `govassist-core` (`core/`) | `govassist.core` | `config`, `timing`, `store` (embedding model, Chroma client, `search`, `warm_up`): the read side of the index | chromadb, sentence-transformers |
| `govassist-ingest` (`ingest/`) | `govassist.ingest` | loaders, cleaning, chunking, incremental indexing; `python -m govassist.ingest` | core, pypdf |
| `govassist-api` (`api/`) | `govassist.api` | `llm`, `workflow`, `rag/`, `compliance/`, `server` (FastAPI) | core, LangGraph, FastAPI |
| `govassist-ui` (`ui/`) | `govassist.ui` | the Streamlit page, theme, HTTP `client` | streamlit, httpx (no backend code) |

```mermaid
flowchart LR
    User([User]) --> UI[Streamlit UI :8501]
    UI -- "HTTP: /llm, /ask/stream (NDJSON)" --> API[FastAPI :8000]
    API --> WF[Main workflow StateGraph]
    Eval[eval.run_eval] --> WF
    Load[loadtest.run] --> WF
    WF --> RAG[[RAG subgraph: retrieve / grade / rewrite]]
    WF --> CC[Compliance tool + rules.yaml]
    RAG --> VS[(Chroma index, ./.chroma)]
    RAG --> LLM[LLM client]
    WF --> LLM
    LLM --> Oll[Ollama :11434]
    LLM -.fallback.-> Dummy[Dummy LLM]
    KB[/data/kb/*.md/] --> Ingest[ingest job] --> VS
```

The API (`govassist.api.server`): `GET /health` (503 until the index exists), `GET /llm`
(the LLM in use, for the mode card), `POST /ask` (the final state) and `POST /ask/stream`,
which sends one JSON line per node run, exactly the `workflow.stream()` updates, then an
`end` line, or an `error` line naming the node that was running. The UI draws the
"Agent steps" panel from these lines as they arrive. Interactive docs at `/docs`.

### Main workflow

`govassist.api.workflow` is a LangGraph `StateGraph` with 8 nodes. The diagram below is
the output of `govassist.api.workflow.export_mermaid()`. Dotted arrows are conditional edges:
the fan-out of one parallel `research_subtask` branch per sub-task (LangGraph `Send`), and
the routing out of `check_completeness` and the one-rewrite loop out of `verify_answer`.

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
	collect_rule_evidence(collect_rule_evidence)
	synthesize_answer(synthesize_answer)
	verify_answer(verify_answer)
	__end__([<p>__end__</p>]):::last
	__start__ --> decompose;
	check_completeness -.-> research_subtask;
	check_completeness -.-> run_compliance_check;
	check_completeness -.-> synthesize_answer;
	collect_rule_evidence --> synthesize_answer;
	decompose --> extract_compliance_params;
	extract_compliance_params -.-> research_subtask;
	research_subtask --> check_completeness;
	run_compliance_check --> collect_rule_evidence;
	synthesize_answer --> verify_answer;
	verify_answer -.-> __end__;
	verify_answer -.-> synthesize_answer;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

| Node | What it does |
|---|---|
| `decompose` | Asks the LLM for a JSON list of 1-4 sub-tasks; a parse or LLM error falls back to one sub-task, so a simple question stays simple. |
| `extract_compliance_params` | Extracts `data_type`, `hosting_region`, `model_type`; sets them only when all three are determinable. |
| `research_subtask` | One parallel branch per sub-task (map-reduce with `Send`): runs the RAG subgraph for its sub-task. Branches write only their own entry of `results` / `attempts` (merge reducers). |
| `check_completeness` | Joins the branches. Conditional edge: every sub-task with no relevant sources is searched once more, in parallel, with a broadened query (at most one extra search per sub-task, relevance still graded against the sub-task), then the flow goes on to the compliance check, or straight to synthesis when there are no parameters. |
| `run_compliance_check` | Calls the compliance tool and logs the verdict as a step. |
| `collect_rule_evidence` | Tool output drives retrieval: for each document an evaluated rule comes from, searches only that document (Chroma `where` filter) with the rules' explanations, so the answer quotes and cites the policy text behind the verdict. |
| `synthesize_answer` | Writes the answer from the sub-task results, the verdict and its rule evidence, lists unanswerable sub-tasks explicitly, and builds the de-duplicated sources. On a rewrite it adds the verifier's feedback to the prompt. |
| `verify_answer` | Grounding check before the answer is returned. Every cited file must be one the searches returned, and an LLM judge (`judge` prompt kind, the same prompt as the evaluation's `--judge`) must find every statement supported by the retrieved chunks. Conditional edge: an unsupported draft goes back to `synthesize_answer` once with the reason; if the rewrite is still unsupported, the answer is returned with a visible "could not confirm" note. A failing judge falls back to the citation check; `VERIFY_ANSWER=off` skips the node. |

`workflow.run(question)` returns the final state; `workflow.stream(question)` yields one
LangGraph `stream_mode="updates"` event per node (the UI uses it to show steps live; each
research row lists the RAG subgraph's own retrieve / grade / rewrite steps, kept in
`results[i]["rag_steps"]`). The
state keys the UI, the evaluation and the load test read are `answer`, `steps`
(`{name, detail, status, duration}`), `sources` (`"file - section"` plus `doc_type`),
`timings` (seconds per stage and per LLM call kind), `call_counts` (calls per stage),
`compliance_result`, `rule_evidence` and `verification` (`{checked, faithful, judge, unsupported_citations, drafts}`).

### RAG subgraph contract

`govassist.api.rag.graph.rag_graph` is a separately compiled LangGraph (`retrieve` ->
`grade_documents` -> `rewrite_query` loop, top-k 4, at most 2 rewrites). Its nodes are
not part of the 6 above, and it runs on its own:

- **Input:** `{"question": str}`, plus an optional first search `query` (the main
  workflow's broadened extra search uses it). Relevance is always graded against the
  `question`, never against a rewritten or broadened query.
- **Output:** `documents` (relevant chunks: `text`, `metadata{source, doc_type, title,
  section}`, `distance`), `rewrites_used` (0-2), `steps` (`[{name, detail}]`) and
  `no_relevant_sources` (bool; when true `documents` is empty).
- **Grading:** in ollama mode one LLM call grades all retrieved chunks and returns a JSON
  list of yes/no (`GRADE_MODE=batch`, the default; an unparseable reply falls back to one
  call per chunk, as does `GRADE_MODE=per_chunk`). Before that, a chunk whose cosine
  distance to the question is above `GRADE_MAX_DISTANCE` (0.75) is irrelevant without an
  LLM call, so an off-topic question costs no grading call at all. The cap is loose on
  purpose: the farthest relevant chunk in the evaluation set is at 0.62, the off-topic
  questions' nearest chunks at 0.79-0.90 (it was chosen on the evaluation questions
  themselves, so a held-out set would be needed to confirm it). In dummy mode a chunk is
  relevant when its cosine distance to the question is at most
  `DUMMY_RELEVANCE_MAX_DISTANCE` (0.60, tuned on the sample knowledge base). With the
  dummy grader a rewrite cannot find anything closer than the first search did, so the
  rewrite loop only pays off with the LLM grader.
- Try it: `uv run python -m govassist.api.rag.graph "Which region may we host customer data in?"`

### Tools

1. **RAG retrieval**: the subgraph above, over a Chroma index of heading-aware chunks
   (500-800 characters, 80 overlap) embedded with `all-MiniLM-L6-v2`. Chunk metadata is
   `source, doc_type, title, section` (plus `path`, `file_hash` for incremental updates).

### Data integration

`python -m govassist.ingest` reads every file under `data/kb/` that has a loader:
Markdown (front matter, headings as sections), plain text, and PDF (one section per page,
the PDF title as document title); add a reader to `govassist.ingest.pipeline.LOADERS` for more formats.
Re-runs are **incremental**: each chunk records its file's path and SHA-256, so only new
and changed files are re-chunked and re-embedded and removed files are deleted from the
index; a change to the embedding model or chunking settings rebuilds it, as does
`--full`. In compose the `ingest` job runs before the API on every `up`, so a changed
knowledge base is picked up then; in a running stack, run `docker compose run --rm ingest`
(the API reads the updated index on its next search).
2. **Compliance check**: `govassist.api.compliance.tool.check_compliance(data_type,
   hosting_region, model_type, scenario="planned_solution")`, a pure function wrapped as
   a LangChain `@tool`. It evaluates `govassist/api/compliance/rules.yaml` (data-only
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
- **Parallel research.** Sub-tasks are independent, so they are researched at the same
  time (`Send` fan-out, joined by `check_completeness`): a question waits for its slowest
  sub-task, not for the sum of them. This only pays off if the LLM server decodes in
  parallel too (`OLLAMA_NUM_PARALLEL`, 1 by default; see the load test).
- **Bounded loops.** At most 2 rewrites inside the subgraph and 1 extra search per
  sub-task in the main workflow, so every run terminates without relying on LangGraph's
  recursion limit.
- **A deterministic compliance engine, not LLM judgement.** The verdict must be
  repeatable and citeable: the same parameters always give the same verdict, and each
  rule names the policy file it comes from. The LLM only extracts the parameters.
- **Three deployables from one uv workspace.** Ingestion, backend and frontend have
  different lifecycles and dependencies: ingestion runs when the knowledge base changes,
  the API serves questions, and the UI needs neither torch nor Chroma (its image is a
  fraction of the backend's). Ingestion as a compose job means the index is written once,
  before the API starts, not by whichever server starts first. The packages share one
  `uv.lock`, so every image and the CI install the same versions; the code stays in one
  repository with one test run.
- **Streamed steps over plain HTTP.** `/ask/stream` sends newline-delimited JSON (one
  `workflow.stream()` update per line) rather than WebSockets or SSE: the UI reads it with
  `httpx`'s `iter_lines()`, and its step-timeline code is the same one that consumed
  `workflow.stream()` in-process. The cost is one local HTTP hop per question
  (milliseconds next to the LLM's seconds).
- **No database server.** Chroma is persisted to a folder (a volume in compose). Fewer
  moving parts for a PoC; the cost is that the API and the load test share one Chroma
  client and one LLM between threads.
- **Built-in timing.** A `timed(stage)` decorator wraps every node and the retrieval, and
  the LLM client records each call by kind. The UI shows the durations and the load test
  derives its bottleneck from the same numbers.
- **No runtime network calls** apart from the local Ollama: the embedding model is baked
  into the backend images, web fonts are not fetched (system fonts), Chroma and Streamlit
  telemetry are off in the containers.

## Run

### With docker compose (recommended)

Needs Docker only. `docker-compose.yml` runs three services built from the one
`Dockerfile` (one target each):

| Service | Image target | What it does |
|---|---|---|
| `ingest` | `ingest` | One-shot job: builds or updates the index in the `chroma_data` volume from `data/kb`, then exits |
| `api` | `api` | FastAPI backend on `:8000` (compose network only): workflow, RAG subgraph, compliance tool |
| `ui` | `ui` | Streamlit frontend on <http://localhost:8501>; talks to the API at `GOVASSIST_API_URL` |

`api` starts once `ingest` succeeded, `ui` once the API is healthy. The backend images
bundle the embedding model; the first ingestion takes about a minute, later ones only
embed new and changed files.

```bash
# Ollama already running on this machine (the default: the API looks for it on the Docker host)
OLLAMA_BASE_URL=http://host.docker.internal:11434 docker compose up -d --build

# dummy LLM only (no model, instant start)
LLM_PROVIDER=dummy docker compose up -d --build

# Ollama in a container next to the app (pulls the model on first start, about 2 GB)
docker compose --profile llm up -d --build
```

`docker compose up -d --build` without variables expects the `llm` profile's Ollama at
`http://ollama:11434`. Open <http://localhost:8501> and click the **Demo** example in the
sidebar. If the API cannot reach Ollama, or the model is not pulled, it uses the dummy
LLM and the sidebar shows the warning.

With the `llm` profile the model may still be downloading when the API starts. The API
then runs on the dummy LLM and probes Ollama again every 30 s (`OLLAMA_REPROBE_SECONDS`);
once `docker compose logs ollama-pull` shows the pull finished, the next question uses the
local model, with no restart. After editing `data/kb`, update the index with
`docker compose run --rm ingest`. `docker compose --profile llm down` stops everything
and keeps the volumes.

One image on its own: `docker build --target api -t govassist-api .` (or `ingest`;
`docker build -t govassist .` builds the `ui` image, the last stage).

### Locally (uv)

The repository is a [uv](https://docs.astral.sh/uv/) workspace: `uv sync` creates
`.venv` with Python 3.13 (from `.python-version`), every package of `packages/` (editable)
and the dev tools, exactly as pinned in `uv.lock`.

```bash
uv sync
uv run python -m govassist.ingest                       # builds ./.chroma from data/kb; re-runs are incremental
uv run uvicorn govassist.api.server:app --port 8000     # backend, http://localhost:8000/docs
uv run govassist-ui                                     # frontend, http://localhost:8501 (2nd terminal)
```

Without Ollama, prefix the API command with `LLM_PROVIDER=dummy`. The UI finds the API at
`http://localhost:8000` by default (`GOVASSIST_API_URL` to change it). `govassist-ui` is
`streamlit run packages/ui/src/govassist/ui/app.py`; run it from the repository root so
Streamlit picks up the theme in `.streamlit/config.toml`.

Tests (dummy LLM, no network; the UI tests drive the real API in-process), lint and type
check (the CI in `.github/workflows/ci.yml` runs the same three):

```bash
uv run pytest -q
uv run ruff check . && uv run mypy
```

Evaluation and load test (they write the result files quoted below; both call the
workflow in-process, so they measure the agent, not HTTP):

```bash
LLM_PROVIDER=dummy uv run python -m eval.run_eval
LLM_PROVIDER=dummy uv run python -m loadtest.run --queries 50 --concurrency 2
LLM_PROVIDER=dummy uv run python -m eval.ablation      # one agentic step off at a time
# the same with the local model, as committed:
uv run python -m eval.run_eval --out eval/results.ollama.md --csv eval/results.ollama.csv
uv run python -m eval.ablation --out eval/ablation.ollama.md
uv run python -m loadtest.run --queries 100 --concurrency 2 --timeout 300 \
  --out loadtest/report.ollama.md --json loadtest/report.ollama.json
```

To add a dependency: `uv add --package govassist-api <name>` (or `govassist-core`,
`govassist-ingest`, `govassist-ui`; `uv add --dev` for a tool), then commit `uv.lock`.

## LLM modes and trade-offs

One setting chooses the provider: `LLM_PROVIDER=ollama` (the default) or
`LLM_PROVIDER=dummy`. `LLM_MODEL` names the Ollama model (default `llama3.2:3b`) and
`OLLAMA_BASE_URL` its address (default `http://localhost:11434`; in the api container
`http://host.docker.internal:11434`). If ollama is chosen but unreachable, the app falls
back to dummy with a WARNING in the log and a banner in the UI, and probes Ollama again
every 30 s (`OLLAMA_REPROBE_SECONDS`), so a later `ollama serve` or finished pull is picked
up without a restart.

Install the local model (once):

```bash
# macOS: brew install ollama   ·   Linux: curl -fsSL https://ollama.com/install.sh | sh
OLLAMA_NUM_PARALLEL=4 ollama serve   # 4 parallel requests (default 1; see the load test)
ollama pull llama3.2:3b         # about 2 GB
```

Then start the app with `LLM_PROVIDER=ollama` (or without the variable).

| | `LLM_PROVIDER=ollama` (`llama3.2:3b`) | `LLM_PROVIDER=dummy` |
|---|---|---|
| Answer quality | Real natural-language answers and decomposition; LLM relevance grading. A 3B model can still miss details, paraphrase away key terms, and cannot judge its own answers (see Evaluation). | Canned and deterministic: decomposition by keyword split, parameters by regex, the answer is a template of the retrieved chunks. Good enough to show the flow, not to read as advice. |
| Latency | About 7 s median per question for one user on an Apple M4 (10 s at 2 concurrent users; see the load test). About 5 LLM calls per question; the answer is the longest. Measured with Ollama running natively; the `ollama` container in compose has no GPU on a Mac, so expect slower answers there. | Milliseconds per question after the embedding model has loaded. |
| Needs | Ollama running, the model pulled, about 4 GB RAM free. | Nothing. |
| Cost, network | $0; only `localhost:11434`, no API key. | $0; no network. |
| Use for | The live demo. | Tests, evaluation, load test, and the on-stage fallback. |

The compliance verdict is identical in both modes: it never comes from the LLM.

Behaviour switches (environment variables, read on every run; the ablation in
`eval/ablation.py` uses them):

| Variable | Default | Effect when changed |
|---|---|---|
| `GRADE_MODE` | `batch` | `per_chunk`: one grading LLM call per retrieved chunk |
| `GRADE_MAX_DISTANCE` | `0.75` | Chunks farther from the question are rejected before LLM grading; `off`: grade every chunk |
| `DECOMPOSE` | `on` | `off`: the question is researched whole, as one sub-task |
| `MAX_REWRITES` | `2` | Query rewrites per RAG subgraph run (`0`-`5`) |
| `EXTRA_SEARCH` | `on` | `off`: no broadened second search for a sub-task with no relevant sources |
| `RULE_EVIDENCE` | `on` | `off`: no search for the policy text behind the evaluated compliance rules |
| `VERIFY_ANSWER` | `on` | `off`: the answer is returned without the grounding check |

## Evaluation results

`eval/questions.yaml` holds 19 questions: 6 single-topic, 6 multi-topic, 4 compliance and
3 out-of-scope (topics the knowledge base does not cover). Each runs through
`workflow.run`. Full report: [eval/results.md](eval/results.md) (and `eval/results.csv`).

What is measured, all deterministic:

- **Answer score**, in-scope questions: half for the fraction of expected keywords found
  in the answer (case-insensitive), half for the fraction of expected source files cited.
  Out-of-scope questions score 1 when the answer cites nothing and says it could not
  answer. An error or an empty answer scores 0.
- **Compliance verdict**: the tool's PASS/FAIL and the exact set of failed rules against
  the expected ones (a test checks that the expected values are what the tool returns).
- **Abstention**: out-of-scope questions answered with "could not answer", and in-scope
  questions wrongly answered that way (false abstentions).
- **Retrieval only, one node**: plain top-4 vector search and the RAG subgraph on each
  question as asked (hit@4, recall@4, MRR, precision over expected files), next to the
  recall of the full workflow with decomposition.
- Optional `--judge`: a local-LLM faithfulness check (does every claim and citation come
  from the retrieved chunks); it never changes the scores. "Answers the workflow's own
  check found supported" in the report is `verify_answer`'s verdict.

Committed runs, 19 questions each, 0 errors: [eval/results.md](eval/results.md) with the
**dummy LLM** (deterministic, reproducible anywhere: **Overall score: 0.96**) and
[eval/results.ollama.md](eval/results.ollama.md) with **`llama3.2:3b`** on Ollama (an
Apple M4). "Before" is the Ollama run of the code before the agentic changes below (kept
for comparison, not committed as a file).

| Metric | Ollama, before | Ollama, now | Dummy, now |
|---|---|---|---|
| Overall score | 0.71 | **0.86** | 0.96 |
| Answer score, in-scope (16) | 0.78 | **0.83** | 0.95 |
| single-topic / multi-topic / compliance | 0.89 / 0.68 / 0.77 | 0.93 / 0.69 / 0.90 | 0.94 / 0.92 / 1.00 |
| Compliance verdict correct (status and failed rules) | 4/4 | 4/4 | 4/4 |
| Out-of-scope questions abstained | 1/3 | **3/3** | 3/3 |
| False abstentions on in-scope questions | 0/16 | 0/16 | 0/16 |
| Workflow recall of expected files | 0.93 | **1.00** | 1.00 |
| Mean / max seconds per question | 16.8 / 64.5 | **7.9 / 21.1** | 0.05 / 0.31 |

| Retrieval (recall of expected files) | Search, question as asked | RAG subgraph | Full workflow |
|---|---|---|---|
| single-topic | 1.00 | 1.00 | 1.00 |
| multi-topic | 0.83 | 0.83 | 1.00 |
| compliance | 0.33 | 0.33 | 1.00 |

Conclusions:

- **Retrieval is no longer the weak part; the small model's wording is.** The workflow
  now cites every expected file (recall 1.00 in both modes). Multi-topic answers still
  score 0.69 with Ollama: they cite the right sources but `llama3.2:3b` paraphrases
  away the expected terms (Q09, Q11 and Q12 keyword scores are 0). A larger model is the
  lever there, not more retrieval.
- **Decomposition is what makes multi-document questions work.** One search over the
  whole question finds 0.83 of the expected files; splitting it into sub-tasks finds all
  of them.
- **Tool output should drive retrieval.** Compliance questions retrieve by their wording
  and find only 0.33 of the policies their verdict rests on. Searching the documents
  behind each evaluated rule (`collect_rule_evidence`) raises that to 1.00 and the
  Ollama compliance score from 0.77 to 0.90. The verdict itself is right every time
  because it comes from the deterministic tool, not from the text.
- **An agentic retry must not lower the bar for relevance.** An early version answered
  "Who won the 2022 FIFA World Cup?" from the AI governance policy: the broadened extra
  search was graded against its own generic wording. Grading now always uses the
  question, chunks far from it are rejected before the LLM sees them, and with no
  relevant source the answer is a fixed abstention: asked anyway, `llama3.2:3b` answered
  "Argentina" and cited a file that does not exist.
- **The LLM must not supply facts the user did not state.** Asked "How do I configure a
  Kubernetes horizontal pod autoscaler?", `llama3.2:3b` extracted all three compliance
  parameters (public data, eu-west, third-party API); the tool then judged a plan nobody
  described, and the answer gave "general guidance" instead of abstaining. A parameter
  now counts only when the question mentions it, and all 3 out-of-scope questions
  abstain (1-6 s each, no answer call).
- **A 3B model cannot judge faithfulness.** On 9 calibration answers the `judge` prompt
  said "no" to 8-9, correct abstentions included, and a variant that lists unsupported
  statements flagged supported ones. `verify_answer` therefore runs only its
  deterministic citation check by default (`VERIFY_JUDGE=on` adds the LLM judge for a
  larger model), and the evaluation's `--judge` column is not reported here.
- The dummy numbers measure the pipeline, not language: its answer is a template of the
  retrieved chunks, so its keyword half rose from 0.89 to 0.95 partly because the
  answer prompt now carries 500 instead of 200 characters per chunk.

## Load-test results

`python -m loadtest.run --queries N --concurrency C`: N queries sampled with replacement
from the evaluation questions (seed 42), C worker threads calling `workflow.run`
in-process. The embedding model and the index are loaded before timing starts
(`ingest.warm_up()`). Latency statistics cover the successful queries.

### With `llama3.2:3b` on Ollama

Committed run: [loadtest/report.ollama.md](loadtest/report.ollama.md) (and `.json`): 100
queries, concurrency 2, `OLLAMA_NUM_PARALLEL=4`, on an Apple M4 (24 GB). "Before" is the
code before the optimizations below, on the same machine and question sample.

| Code | `OLLAMA_NUM_PARALLEL` | Concurrency | Queries | Errors | Throughput (q/s) | p50 | p95 | p99 | Max | LLM calls / query |
|---|---|---|---|---|---|---|---|---|---|---|
| Before | 1 | 1 | 50 | 0 | 0.079 | 13.0 s | 22.1 s | 22.9 s | 22.9 s | 16.1 |
| Before | 1 | 2 | 100 | 0 | 0.081 | 19.8 s | 40.7 s | 117.4 s | 155.1 s | 19.4 |
| Before | 1 | 4 | 50 | 0 | 0.092 | 41.9 s | 63.7 s | 66.5 s | 66.5 s | 16.1 |
| After | 1 | 1 | 50 | 0 | 0.120 | 7.6 s | 16.2 s | 21.1 s | 21.1 s | 5.1 |
| After | 1 | 4 | 50 | 0 | 0.139 | 26.2 s | 52.2 s | 57.8 s | 57.8 s | 5.1 |
| After | 4 | 1 | 50 | 0 | 0.133 | 7.0 s | 15.8 s | 16.0 s | 16.0 s | 5.1 |
| After | 4 | 2 | 100 | 0 | 0.178 | 10.1 s | 22.6 s | 24.4 s | 25.7 s | 5.0 |
| After | 4 | 4 | 50 | 0 | 0.176 | 20.2 s | 48.1 s | 50.3 s | 50.3 s | 5.1 |

Where a query's time goes, before and after (concurrency 1, one Ollama sequence):

| LLM call kind | Before: calls / query | Before: s / query | After: calls / query | After: s / query |
|---|---|---|---|---|
| `answer` | 1.00 | 7.27 | 0.90 | 5.29 |
| `grade` | 13.04 | 3.13 | 0.06 | 0.01 |
| `extract_params` | 1.00 | 0.98 | 1.00 | 0.97 |
| `grade_batch` | – | – | 1.94 | 1.83 |
| `decompose` | 1.00 | 1.04 | 1.00 | 0.77 |
| `rewrite` | 0.06 | 0.09 | 0.24 | 0.13 |

| Grading (concurrency 1, `OLLAMA_NUM_PARALLEL=4`, 50 queries) | Grading calls / query | Grading s / query | Mean latency | p50 |
|---|---|---|---|---|
| One call per chunk, no distance gate | 9.4 | 3.59 s | 9.5 s | 9.5 s |
| One call per chunk, distance gate | 7.7 | 3.22 s | 9.0 s | 7.9 s |
| One call per search (batch), distance gate: the default | 2.0 | 1.30 s | 7.5 s | 7.0 s |

Bottleneck analysis:

- The LLM calls are the whole cost. Before the changes a query spent 12.5 s in LLM
  calls and 0.1 s in retrieval (under 1%). The answer was the single longest call
  (7.3 s); relevance grading was the most frequent one, 13 calls per query, one per
  retrieved chunk.
- Fewer calls, not faster calls, is what worked. Batch grading (one call per search)
  and the distance gate (no call for chunks far from the question) cut grading from
  3.6 to 1.3 s per query; a decompose prompt that no longer splits simple questions
  (3.2 → 1.9 sub-tasks per query) cut the rest. A query went from 16.1 to 5.1 LLM
  calls, and an off-topic question costs no answer call at all.
- Ollama served one request at a time. With the default `OLLAMA_NUM_PARALLEL=1`,
  throughput barely moves from 1 to 4 concurrent users (0.079 → 0.092 q/s before, 0.120
  → 0.139 after) while the median latency more than triples: requests queue inside
  Ollama, and a query's parallel sub-task branches queue the same way. With 4 parallel
  sequences, one user gains 11% (the grading branches overlap) and 4 users 27% (0.139
  → 0.176 q/s, median 26.2 → 20.2 s). Not 4x: the GPU is the ceiling, and these prompts
  are mostly prompt processing (chunk text), which batching speeds up little.
- What is left is answer generation: 5.3 s of a 7 s median for one user.

Optimization suggestions:

- **Done: cut the LLM calls and let Ollama decode in parallel.** Batch grading, the distance gate, the LLM-free abstention and the tighter decompose prompt, plus `OLLAMA_NUM_PARALLEL=4` (set in `docker-compose.yml`). At concurrency 2 over 100 queries: throughput 0.081 → 0.178 q/s (2.2x), median 19.8 → 10.1 s, p99 117.4 → 24.4 s, 0 errors.
- **Next: stream the answer and cache it.** Streaming `answer` tokens into the UI cuts the perceived wait to the first words (the 5.3 s is generation); a cache keyed on the normalised question and the index version skips the whole run for repeated demo questions. Beyond that, a larger GPU or a smaller quantisation is the lever.

### With the dummy LLM

[loadtest/report.md](loadtest/report.md) (and `loadtest/report.json`): 50 queries,
concurrency 2, dummy LLM, so the numbers measure the pipeline without a model. Total
duration 1.09 s, 50 successes, 0 errors, throughput 45.95 successful queries/s, p50
0.016 s, p95 0.134 s, max 0.297 s. Main bottleneck: **Retrieval** (0.032 s per query,
embedding the query and the vector search).

The first dummy run found a correctness bug rather than a slow stage: 2 of 50 queries
failed (`KeyError`, `AttributeError`) because the first concurrent queries raced on the
lazily created Chroma client and embedding model, and the cold start cost about 4 s
(max latency 4.062 s). The client and model are now created once behind a lock and
warmed up before serving; no run since has had an error.

## Limitations

- Proof of concept: single user, no authentication, no HA or scaling. Keep port 8501 on
  localhost or behind a firewall.
- The Ollama numbers come from one machine (Apple M4, 24 GB) and one model
  (`llama3.2:3b`); the 19-question evaluation set is small, and the distance cap and
  prompts were tuned on it, so a held-out set would be needed to confirm the scores.
- `llama3.2:3b` cannot judge faithfulness reliably, so the answer check is citation-only
  by default.
- The knowledge base is 19 sample documents. Ingestion is incremental and reads Markdown,
  text and PDF, but has no OCR for scanned PDFs and no table extraction.
- The compliance rules cover three structured parameters (data type, hosting region,
  model type) and two scenarios; anything else in a question is not checked.
- No conversation memory: each question is answered on its own.
- The container image is CPU-only and not size- or security-hardened.

## Specification

Stories, designs and plans live in the software factory project `pwc` and are read
through the `software-factory` MCP server (see `INTEGRATION.md`).
