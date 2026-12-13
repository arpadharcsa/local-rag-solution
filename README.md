# Agentic RAG Engineering & AI Governance Assistant (PoC)

A Python/LangGraph Agentic RAG assistant over a small Engineering, Architecture & AI
Governance knowledge base: ADRs, runbooks, and security and AI-governance policies. It
decomposes a complex question into sub-tasks, researches each one through a reusable RAG
subgraph, runs a deterministic compliance-check tool, and answers with sources. A
Streamlit page shows every step. It is built for a ten-minute stakeholder demo at $0
running cost: a local open-source LLM through Ollama.

The architecture is documented as a Structurizr (C4) workspace in [docs/](docs/README.md), and a
Hungarian walk-through of the task's requirements is in [docs/hu/README.md](docs/hu/README.md); see
[Documentation](#documentation).


## Problem

**Why the problem matters.** Engineering decisions are spread across ADRs, incident runbooks
and security and AI-governance policies. A plan that breaks one of them, such as customer
data sent to a third-party model outside the EU, is expensive to undo once it is built, and
the rule it breaks is often in a document its author never opened.

**The user need.** A developer, tech lead or architect planning "a customer-data chatbot in a
non-EU region using a third-party model" wants to know, before building it, whether the plan
is allowed and which documents say so. Today they find and read several documents and work
it out by hand. Keyword search finds documents, not answers, and a plain chatbot answers
without saying where the answer came from.

**Why agentic RAG.** One such question needs several searches, a rule check and a search that
depends on the result of that check. A fixed retrieve-then-answer pipeline does none of
these; [the next section](#why-agentic-rag-not-plain-rag) measures what each step adds.

This assistant gives one interface that:

- splits a multi-topic question into sub-tasks and researches each one separately;
- searches again when a sub-task finds nothing relevant, and says which parts it could
  not answer instead of guessing;
- cites the file and section behind every answer;
- returns a structured, repeatable PASS/FAIL compliance verdict, each rule cited to the
  policy it comes from.

The knowledge base is 19 self-written Markdown documents in `data/kb/` (7 ADRs, 7 policies, 5 runbooks).

### Why agentic RAG, not plain RAG

A plain retrieve-then-answer pipeline fails this problem in specific ways, and each
agentic step exists for one of them. The ablation runs the 19 evaluation questions with
one step switched off at a time (`python -m benchmarks.eval.run_eval --ablation`;
[reports/eval/ablation.md](reports/eval/ablation.md), with `qwen3.5:9b`):

| Plain RAG failure | Agentic step | Full workflow → step switched off |
|---|---|---|
| One search over a multi-topic question returns chunks for whichever topic dominates the embedding | `decompose` + one parallel `research_subtask` per sub-task | context recall 1.00 → 0.85; on multi-topic questions 1.00 → 0.75 |
| A compliance answer cites what the question mentions, not the policies the verdict rests on | deterministic compliance tool + `collect_rule_evidence` | context recall on compliance questions 1.00 → 0.79 |
| The answer names no source, or cites a file no search returned | `verify_answer` (citation check; rewrite once) | no change: every draft of the full workflow passed the check, so nothing was rewritten |
| A weak search result is answered anyway | relevance grading, query rewrites, explicit "could not answer" | rewrites off: no change (1.00) |
| All of the above | all off: retrieve, grade, answer | context recall 1.00 → 0.74, on compliance questions 1.00 → 0.33; 2.0 instead of 3.6 LLM calls, 15 instead of 21 s per question |

Decomposition and tool-driven retrieval carry the measurable gain: the answer is written from the
right documents. Query rewrites do not change the result on this knowledge base, because the first
search nearly always finds something relevant. They cost nothing unless they fire, so they stay on
for the cases where it does not. The gain does not show in the semantic similarity of the answers,
which is 0.78 with and without the agentic steps; see
[Evaluation results](#evaluation-results) for why.

## Architecture

A [uv](https://docs.astral.sh/uv/) workspace: four packages under `packages/`, three
deployables. Ingestion is a job that writes the index, the API owns the agent and reads
the index, and the Streamlit UI only talks HTTP to the API. The evaluation script calls the
workflow in-process; the load test sends HTTP requests to the API, like the UI.

| Package (`packages/…`) | Module | Contents | Depends on |
|---|---|---|---|
| `govassist-core` (`core/`) | `govassist.core` | `config`, `timing`, `embeddings`, `vector_index` (the `VectorIndex` port), `chroma_index` (its Chroma adapter), `store` (`open_vector_index`, `search`, `warm_up`) | langchain-chroma, langchain-huggingface |
| `govassist-ingest` (`ingest/`) | `govassist.ingest` | `sources`, `loaders`, `documents` (metadata) and `markdown` (front matter, cleaning), `chunking` (LangChain text splitters), `pipeline` (incremental indexing with LangChain's indexing API), `cli` (`python -m govassist.ingest`) | core, pypdf, langchain-text-splitters, langchain-classic |
| `govassist-api` (`api/`) | `govassist.api` | `server` (FastAPI), `workflow/`, `state` (the state contract), `rag/`, `tools/` (search, `compliance/`), `llm`, `prompts/` (one system prompt per kind) | core, LangGraph, FastAPI |
| `govassist-ui` (`ui/`) | `govassist.ui` | the Streamlit page `app`, its step `timeline`, HTTP `client` | streamlit, httpx (no backend code) |

```mermaid
flowchart LR
    User([User]) --> UI[Streamlit UI :8501]
    UI -- "HTTP: /llm, /ask/stream (NDJSON)" --> API[FastAPI :8000]
    API --> WF[Main workflow StateGraph]
    Eval[benchmarks.eval.run_eval] --> WF
    Load[Locust load test] -- "HTTP: /ask" --> API
    WF --> RAG[[RAG subgraph: retrieve / grade / rewrite]]
    WF --> CC[Compliance tool + data/rules]
    RAG --> VS[(Chroma index, ./.chroma)]
    RAG --> LLM[LLM client]
    WF --> LLM
    LLM --> Oll[Ollama :11434]
    KB[/data/kb/*.md/] --> Ingest[ingest job] --> VS
```

The API (`govassist.api.server`): `GET /health` (503 until the index exists), `GET /llm`
(the model in use, or 503 with the reason it is unavailable, for the LLM status card), `POST /ask`
(the final state, or 503 with the reason while the model or the index is missing) and `POST /ask/stream`, which sends one JSON line per node run, exactly the `workflow.stream()` updates, then an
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
	request_compliance_check(request_compliance_check)
	research_subtask(research_subtask)
	check_completeness(check_completeness)
	run_compliance_check(run_compliance_check)
	collect_rule_evidence(collect_rule_evidence)
	synthesize_answer(synthesize_answer)
	verify_answer(verify_answer)
	__end__([<p>__end__</p>]):::last
	__start__ --> decompose;
	check_completeness -.-> run_compliance_check;
	check_completeness -.-> synthesize_answer;
	collect_rule_evidence --> synthesize_answer;
	decompose --> request_compliance_check;
	request_compliance_check -.-> research_subtask;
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
| `decompose` | Asks the LLM for a JSON list of 1-4 sub-tasks; an answer that is not a usable list falls back to one sub-task. An unreachable LLM fails the run. |
| `request_compliance_check` | Offers the compliance tool to the LLM (`bind_tools`): the model calls it or not, and chooses the arguments (`data_type`, `hosting_region`, `model_type`, `scenario`). Invalid arguments skip the check. A question that does not mention data, region and model skips the LLM call. |
| `research_subtask` | One parallel branch per sub-task (map-reduce with `Send`): runs the RAG subgraph for its sub-task. Branches write only their own entry of `results` (merge reducer). |
| `check_completeness` | Joins the branches and writes the sub-tasks with no relevant sources to `unanswered`, which the answer reports. Conditional edge: on to the compliance check, or straight to synthesis when the model did not request it. |
| `run_compliance_check` | Runs the tool call the model requested and logs the verdict as a step. |
| `collect_rule_evidence` | Tool output drives retrieval: for each document an evaluated rule comes from, searches only that document (Chroma `where` filter) with the rules' explanations, so the answer quotes and cites the policy text behind the verdict. |
| `synthesize_answer` | Writes the answer from the sub-task results, the verdict and its rule evidence, lists unanswerable sub-tasks explicitly, and builds the de-duplicated sources. On a rewrite it adds the verifier's feedback to the prompt. |
| `verify_answer` | Grounding check before the answer is returned. The answer must name at least one of its sources (file or document title), and every file it cites must be one the searches returned. Conditional edge: an unsupported draft goes back to `synthesize_answer` once with the reason; if the rewrite is still unsupported, the answer is returned with a visible "could not confirm" note. `GOVASSIST_VERIFY_ANSWER=off` skips the node. |

`workflow.run(question)` returns the final state plus the run's `timings` (seconds per
stage and per LLM call kind) and `call_counts` (calls per stage); `workflow.stream(question)` yields one
LangGraph `stream_mode="updates"` event per node (the UI uses it to show steps live; each
research row lists the RAG subgraph's own retrieve / grade / rewrite steps, kept in
`results[i]["rag_steps"]`). The
state keys the UI, the evaluation and the load test read are `answer`, `steps`
(`{name, detail, status, duration}`), `sources` (`"file - section"` plus `doc_type`),
`compliance_result` (`null` when the check was skipped), `unanswered` and `rule_evidence`.

### RAG subgraph contract

`govassist.api.rag.graph.rag_graph` is a separately compiled LangGraph (`retrieve` ->
`grade_documents` -> `rewrite_query` loop, top-k 4, at most 2 rewrites). Its nodes are
not part of the 8 above, and it runs on its own:

- **Input:** `{"question": str}`, also the first search query. Relevance is always graded
  against the `question`, never against a rewritten query.
- **Output:** `documents` (relevant chunks: `text`, `metadata{source, doc_type, title,
  section}`, `distance`), `rewrites_used` (0-2), `steps` (`[{name, detail}]`) and
  `no_relevant_sources` (bool; when true `documents` is empty).
- **Grading:** one LLM call grades all retrieved chunks and returns a JSON
  list of yes/no (an unusable reply keeps all the chunks it was asked about). Before that, a chunk whose cosine
  distance to the question is above `GOVASSIST_GRADE_MAX_DISTANCE` (0.75) is irrelevant without an
  LLM call, so an off-topic question costs no grading call at all. The cap is loose on
  purpose: the farthest relevant chunk in the evaluation set is at 0.62, the off-topic
  questions' nearest chunks at 0.79-0.90 (it was chosen on the evaluation questions
  themselves, so a held-out set would be needed to confirm it).
- Try it: `uv run python -m govassist.api.rag.graph "Which region may we host customer data in?"`

### Tools

Both live in `govassist.api.tools`, one subpackage each with the tool in `tool.py`:
`knowledge_retrieval/` wraps the index search of `govassist.core.store`; `compliance/` also holds
the rules and the check behind its tool.

1. **Knowledge-base search**: `govassist.api.tools.search_tool`, semantic search over
   a Chroma index of heading-aware chunks (at most 800 characters, 80 overlap) embedded with
   `all-MiniLM-L6-v2`. The RAG subgraph calls it for every query, and `collect_rule_evidence`
   calls it with `source` to search one document. Chunk metadata is `source, doc_type, title,
   section` (plus `path` for incremental updates).
2. **Compliance check**: `govassist.api.tools.compliance.check.check_compliance(workload, rules)`,
   a pure function of a typed `Workload` (`data_type`, `hosting_region`, `model_type`,
   `scenario="planned_solution"`) and the rules it is given. It returns `{status: pass|fail,
   results: [{rule_id, passed, explanation, source}]}`; each `source` is a knowledge-base
   file. The rules in `data/rules/compliance-rules.yaml` (`GOVASSIST_RULES_FILE`) are allow-lists (`when` a workload
   matches, `require` these values; data only, no `eval`), so anything a rule does not
   allow fails. `load_rules()` validates the file when the API starts and refuses a
   malformed one. The LLM calls the check through the LangChain tool
   `govassist.api.tools.compliance_tool`: it reads
   the tool's description and argument schema and answers with a call, which the workflow
   validates and runs.

These are the two tools of the workflow, both LangChain tools (`search_knowledge_base` and
`check_compliance`); the second one is not retrieval. The model requests the compliance check
through a tool call; retrieval runs for every sub-task, so there the model decides the input only:
the sub-tasks and the rewritten queries.

Two checks in code limit the tool call, because a small model such as `llama3.2:3b` calls a tool it is
offered for almost any question, with invented arguments. They also save an LLM call: the tool is offered only when the question mentions data, a
region and a model, and an `incident` scenario counts only with incident wording.

### Data integration

`python -m govassist.ingest` brings the index up to date with `data/kb/`. The process
(`govassist.ingest.pipeline.run`) is one stream of stages, each behind a small seam, so a new
storage, format, chunking strategy or vector store is one new implementation plus one wiring line:

```mermaid
flowchart LR
    Src["DocumentSource<br/>(sources)<br/>LocalFolderSource"] -- "paths, bytes" --> Load["loader per suffix<br/>(loaders.LOADERS)<br/>md, txt, pdf"]
    Load -- "Markdown-like text" --> Prep["prepare_document<br/>(documents, markdown)<br/>front matter, cleaning, metadata"]
    Prep -- "body + metadata" --> Chunk["Chunker<br/>(chunking)<br/>MarkdownSectionChunker"]
    Chunk -- "chunks (lazy)" --> Idx["LangChain index()<br/>+ record manager<br/>hash, embed new, delete stale"]
    Idx --> VS[("VectorIndex<br/>(core.vector_index)<br/>ChromaIndex")]
```

| To add | Implement | Wire it in |
|---|---|---|
| a file format | a `bytes -> str` loader producing Markdown-like text | `LOADERS` in `govassist.ingest.loaders`, and the suffix in `config.KB_FILE_SUFFIXES` |
| a storage (object store, wiki export ...) | `DocumentSource`: `paths()` and `read_bytes(path)` | `govassist.ingest.pipeline.ingest` (the composition root) |
| a chunking strategy | `Chunker`: `name` and `split(text, metadata)` | `govassist.ingest.pipeline.ingest` |
| a vector store | `VectorIndex`: `built_version`, `recreate`, `langchain_store`, `count`, `search` (cosine distances) | `govassist.core.store.open_vector_index`, used by ingestion and the API alike |

The defaults: Markdown (front matter, headings as sections), plain text, and PDF (one
section per page, the PDF title as document title); sections come from LangChain's
`MarkdownHeaderTextSplitter`, chunks of at most 800 characters (80 overlap) from its
`RecursiveCharacterTextSplitter`. A file that cannot be read or is empty is skipped with a
warning. Files are read and chunked while earlier batches are embedded, so memory holds about
one embedding batch, not the whole knowledge base.

Re-runs are **incremental** through LangChain's indexing API: a record manager
(`records.sqlite` in the index folder) keeps a hash of every chunk, so only new chunks are
embedded and the chunks of changed and removed files are deleted from the index; a change to
the embedding model or the chunker (its name carries its settings) rebuilds it, as does
`--full`. Each run logs the stage it is in and the wiring it uses (`Pipeline: source=…, chunker=…,
index=…`) and ends with a summary: files per doc type, chunks added / unchanged / removed, and
the seconds per stage (`Stages: open …, discover …, read …, chunk …, embed+write …, total …`; `open` includes loading
the embedding model).
In compose the `ingest` job runs before the API on every `up`, so a changed
knowledge base is picked up then; in a running stack, run `docker compose run --rm ingest`
(the API reads the updated index on its next search).

## Design decisions

Each decision is also recorded, with its context and consequences, in
[docs/architecture/decisions/](docs/architecture/decisions/).

- **One LLM abstraction that fails loudly.** Every node calls `get_llm()` and then `invoke`,
  `invoke_structured` or `invoke_tool` with its prompt kind. The client pings Ollama (`/api/tags`, 2 s) and
  checks that the model is pulled; if not, it raises `LLMUnavailableError` with the reason
  (and the `ollama pull` command), which the API reports on `GET /llm` and the UI shows.
  Only a working client is cached, so Ollama is probed again until it is ready. The
  production code has no canned answers: the tests inject a deterministic test double
  (`tests/support/dummy_llm.py`) behind the same `BaseLLM` interface, so they run with no model.
  The system prompts are Markdown files, one per prompt kind, in `govassist/api/prompts/`;
  after editing one, run the evaluation again, because the scores were measured with these texts.
- **RAG as a separate subgraph.** Retrieval, grading and bounded query rewriting are one
  reusable module with one input key and four output keys, so the main workflow only orchestrates and the
  subgraph can be tested and invoked on its own.
- **Parallel research.** Sub-tasks are independent, so they are researched at the same
  time (`Send` fan-out, joined by `check_completeness`): a question waits for its slowest
  sub-task, not for the sum of them. This only pays off if the LLM server decodes in
  parallel too (`OLLAMA_NUM_PARALLEL`, 1 by default; see the load test).
- **Bounded loops.** At most 2 rewrites inside the subgraph and 1 answer rewrite in the
  main workflow, so every run terminates without relying on LangGraph's
  recursion limit.
- **A deterministic compliance engine, not LLM judgement.** The verdict must be
  repeatable and citeable: the same parameters always give the same verdict, and each
  rule names the policy file it comes from. The LLM requests the check and chooses its arguments.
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
- **Collaborators behind module-level seams, not injected.** The nodes reach the LLM through
  `get_llm()` and the tools as module-level objects, and the tests replace those. Passing
  them into a graph builder would make the dependencies explicit, at the cost of a closure or
  a runtime context around every node. With one LLM provider and one index that is not worth
  it for a PoC; a second deployment variant would change that. Two seams are
  explicit already: `check_compliance(workload, rules)` is pure, and `grade(llm, ...)` takes its LLM.
- **No database server.** Chroma is persisted to a folder (a volume in compose). Fewer
  moving parts for a PoC; the cost is that concurrent requests to the API share one Chroma
  client and one LLM between threads.
- **Built-in timing.** The `workflow_node` decorator times every node, `measure` wraps the search
  tool, and the LLM client records each call by kind. The UI shows the durations and the load test
  derives its bottleneck from the same numbers.
- **No runtime network calls** apart from the local Ollama: the embedding model is baked
  into the backend images, web fonts are not fetched (system fonts), Chroma and Streamlit
  telemetry are off in the containers.

## Run

### With docker compose (recommended)

Needs Docker only. `docker-compose.yml` runs the whole stack, its LLM included; the API
never calls an Ollama outside it. Three services are built from the one `Dockerfile` (one
target each), two run the pinned `ollama/ollama` image, and two optional ones show the evaluation runs and the
architecture documentation:

| Service | Image | What it does |
|---|---|---|
| `ollama` | `ollama/ollama` | The local LLM server on `:11434` (compose network only), models in the `ollama_data` volume |
| `ollama-pull` | `ollama/ollama` | One-shot job: pulls `GOVASSIST_LLM_MODEL` (default `qwen3.5:9b`, about 6.6 GB) into `ollama`, then exits |
| `ingest` | target `ingest` | One-shot job: builds or updates the index in the `chroma_data` volume from `data/kb`, then exits |
| `api` | target `api` | FastAPI backend on `:8000` (compose network only): workflow, RAG subgraph, compliance tool |
| `ui` | target `ui` | Streamlit frontend on <http://localhost:8501>; talks to the API at `GOVASSIST_API_URL` |
| `mlflow` | `ghcr.io/mlflow/mlflow` | Optional, profile `analytics`: browse the evaluation runs on <http://localhost:5001> (see [Locally (uv)](#locally-uv)) |
| `structurizr` | `structurizr/structurizr` | Optional, profile `docs`: the architecture documentation on <http://localhost:8080> (see [Documentation](#documentation)) |

`api` starts once `ingest` and `ollama-pull` succeeded, so it never starts without its
model; `ui` starts once the API is healthy. The backend images bundle the embedding model;
the first start downloads the LLM and the first ingestion takes about a minute, later ones
only embed new and changed files.

```bash
docker compose up -d --build
```

Open <http://localhost:8501> and click the first example in the sidebar (the demo question:
a customer-data chatbot in a non-EU region with a third-party model). If Ollama stops
later, the sidebar shows "LLM: unavailable" with the reason and questions fail until it is
back; the API probes it again on its next call, with no restart. After editing `data/kb`,
update the index with `docker compose run --rm ingest`; after editing `data/rules`, rebuild
the API with `docker compose up -d --build api`. `docker compose down` stops
everything and keeps the volumes. On a Mac the `ollama` container has no GPU, so answers
are slower than with a native Ollama (the latency numbers below were measured natively).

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

Start Ollama first (see [LLM setup and trade-offs](#llm-setup-and-trade-offs)). The UI finds the API at
`http://localhost:8000` by default (`GOVASSIST_API_URL` to change it). `govassist-ui` is
`streamlit run packages/ui/src/govassist/ui/app.py`.

Tests use a deterministic test-double LLM (`tests/support/dummy_llm.py`), so they need no
model and no network. They live in `tests/`, one folder per kind:

| Folder | What it checks | Real parts |
| --- | --- | --- |
| `tests/unit/<package>/` | one module at a time (core, ingest, api, ui, benchmarks) | none: fakes for the index, the API and the LLM |
| `tests/integration/` | ingestion, the RAG subgraph, the HTTP API, the Streamlit page, the load test script | Chroma + the embedding model, FastAPI `TestClient`, Streamlit `AppTest`, the `locust` command |
| `tests/e2e/` | the whole workflow on the sample KB (smoke test) | everything except the LLM |
| `tests/packaging/` | Dockerfile, compose and README against the committed results | the repository files |

Shared fixtures are in `tests/conftest.py`, and test doubles and constants in `tests/support/`. Lint
and type check run with the tests in CI (`.github/workflows/ci.yml`):

```bash
uv run pytest -q                       # every test
uv run pytest -q tests/unit            # one kind (seconds, no model download)
uv run pytest -q --cov                 # with the coverage floor, as in CI
uv run ruff check . && uv run mypy
```

Each run writes its results to `reports/tests/` (JUnit `junit.xml`, coverage data;
`--cov-report=html` adds `reports/tests/html/`). The folder is gitignored.

The evaluation and the load test are benchmarks, not tests. They live in `benchmarks/` and need the
local model. The evaluation calls the workflow in-process; the load test
([Locust](https://locust.io)) needs the API running on port 8000. They write the committed result files quoted below to `reports/eval/` and `reports/loadtest/`:

```bash
uv run python -m benchmarks.eval.run_eval
uv run python -m benchmarks.eval.run_eval --ablation   # one agentic step off at a time
uv run locust                                  # load test: 100 questions, 2 users; -u 4 for 4 users
```

Every evaluation run is also stored in a local [MLflow](https://mlflow.org) database (`.mlflow/`, gitignored).
Its UI shows each question with its answer, its scores and the trace of every workflow step and LLM
call, and compares runs side by side. After at least one evaluation run, start it and open
<http://localhost:5001>, experiment `govassist-eval`, "Evaluation runs":

```bash
docker compose --profile analytics up -d mlflow     # stop: docker compose stop mlflow
```

The container mounts `.mlflow/` read-only, so it only shows results; a new run appears after a page
reload. Without any run yet it does not start ("bind source path does not exist").

To add a dependency: `uv add --package govassist-api <name>` (or `govassist-core`,
`govassist-ingest`, `govassist-ui`; `uv add --dev` for a tool), then commit `uv.lock`.

## LLM setup and trade-offs

The app runs on a local model served by Ollama. `GOVASSIST_LLM_MODEL` names the model (default
`qwen3.5:9b`) and `GOVASSIST_OLLAMA_BASE_URL` its address: in compose always the stack's own
`http://ollama:11434`, locally `http://localhost:11434` by default. If Ollama is
unreachable or the model is not pulled, `GET /llm` answers 503 with the reason, the UI
shows "LLM: unavailable", and questions fail with that error. The API probes Ollama again
on the next call, so a later `ollama serve` or finished pull is picked up without a restart.

For local development with uv (compose brings its own Ollama), install the model once:

```bash
# macOS: brew install ollama   ·   Linux: curl -fsSL https://ollama.com/install.sh | sh
OLLAMA_NUM_PARALLEL=4 ollama serve   # 4 parallel requests (default 1; see the load test)
ollama pull qwen3.5:9b               # about 6.6 GB
```

Trade-offs of `qwen3.5:9b`:

| | `qwen3.5:9b` on Ollama |
|---|---|
| Answer quality | The best of the three models compared below: it finds every expected document and cites fewer unneeded ones. It can still state something wrong about a real source, and no step checks that (see [Limitations](#limitations)). |
| Latency | About 23 s median per question for one user on an Apple M4, up to 81 s for a compliance question (mean 38 s at 2 concurrent users; see the load test). About 4 LLM calls per question; the answer is the longest. Measured with Ollama running natively. The `ollama` container in compose has no GPU on a Mac: there a simple question took about 1 minute and the demo question 2.5 minutes. |
| Needs | Ollama 0.30 or later running, the model pulled, about 8 GB RAM free. |
| Cost, network | $0; only `localhost:11434`, no API key. |

Why this model: seven local models with tool calling, compared on the same questions, prompts and machine
([reports/eval/models.md](reports/eval/models.md) has the method, every question and the details).
"Setups checked right" and "General questions left unchecked" count the compliance tool call on 56 questions;
the other columns are the 19 evaluation questions.

| Model | Download | Setups checked right (of 32) | General questions left unchecked (of 24) | Verdict correct | Context recall | Context precision | Seconds per question |
|---|---|---|---|---|---|---|---|
| `qwen3.5:9b` (default) | 6.6 GB | 32 | 22 | 1.00 | 1.00 | 0.78 | 24.6 |
| `qwen3.5:4b` | 3.3 GB | 28 | 23 | 1.00 | 1.00 | 0.76 | 17.6 |
| `gemma4:e4b` | 6.6 GB | 25 | 24 | 0.75 | 1.00 | 0.73 | 15.8 |
| `granite4.1:3b` | 2.1 GB | 32 | 6 | 1.00 | 1.00 | 0.67 | 9.0 |
| `llama3.2:3b` | 2.0 GB | 32 | 3 | 1.00 | 0.97 | 0.67 | 9.0 |
| `ministral-3:3b` | 3.0 GB | 8 | 24 | 0.00 | 0.84 | 0.62 | 13.4 |
| `lfm2.5:8b` | 5.2 GB | 0 | 24 | 0.00 | 0.82 | 0.60 | 16.1 |

`qwen3.5:9b` is the only one that gets both kinds of question nearly always right. If speed matters more, for
example in compose on a Mac, set `GOVASSIST_LLM_MODEL=qwen3.5:4b`: about 30% faster, with every verdict of the
evaluation right, but it skipped 4 of the 32 setups. `llama3.2:3b` and `granite4.1:3b` are nearly three times as
fast, but request the check for most general questions too. `gemma4:e4b` skips the check on the demo question,
`ministral-3:3b` rarely requests it with this prompt, and `lfm2.5:8b` writes out its reasoning even when told not
to, which the client does not handle.

Qwen 3.5 can write out its reasoning before it answers. The client switches that off (`reasoning=False`),
because the reasoning would use up the output limit of each call before the answer starts.

The other answers the code reads (sub-tasks, relevance verdicts) are structured calls:
`ChatOllama.with_structured_output(..., method="json_schema")` hands a pydantic schema to Ollama,
which constrains the output to it, so no JSON is fished out of free text. Each schema is the format
its prompt already asks for (a JSON list): wrapping the batch verdicts in a JSON object made
`llama3.2:3b` grade a fifth fewer chunks relevant and trigger needless query rewrites. With the
matching formats the evaluation scores are unchanged.

The compliance check is a tool call (`ChatOllama.bind_tools`), so `GOVASSIST_LLM_MODEL` must name a
model that supports tools. Ollama does not constrain a tool call to its schema, so the workflow validates
the arguments. The verdict never comes from the LLM: the same arguments always give the same verdict.

### Configuration

Every setting is a `GOVASSIST_*` environment variable, or a line in a `.env` file in the
working directory (a real environment variable wins). [`.env.example`](.env.example) lists them
all with their defaults: `cp .env.example .env` and uncomment what you change. The fields of
`Settings` in `packages/core/src/govassist/core/config.py` define names, types and ranges; a
value outside them stops the API or ingestion with an error naming the variable. The API
and the ingestion log the settings in effect at start-up. `.env` is git- and docker-ignored.

Behaviour switches (read on every run). `GOVASSIST_DECOMPOSE`, `GOVASSIST_RULE_EVIDENCE` and
`GOVASSIST_VERIFY_ANSWER` exist only so that `benchmarks/eval/run_eval.py` can switch one agentic
step off at a time; leave them on:

| Variable | Default | Effect when changed |
|---|---|---|
| `GOVASSIST_GRADE_MAX_DISTANCE` | `0.75` | Chunks farther from the question are rejected before LLM grading; `off`: grade every chunk |
| `GOVASSIST_DECOMPOSE` | `on` | `off`: the question is researched whole, as one sub-task |
| `GOVASSIST_MAX_REWRITES` | `2` | Query rewrites per RAG subgraph run (`0`-`5`) |
| `GOVASSIST_RULE_EVIDENCE` | `on` | `off`: no search for the policy text behind the evaluated compliance rules |
| `GOVASSIST_VERIFY_ANSWER` | `on` | `off`: the answer is returned without the grounding check |

## Evaluation results

`benchmarks/eval/questions.yaml` holds 19 questions: 6 single-topic, 6 multi-topic, 4 compliance and
3 out-of-scope (topics the knowledge base does not cover). Each runs through
`workflow.run`. Full report: [reports/eval/results.md](reports/eval/results.md) (and `reports/eval/results.csv`).

[Ragas](https://docs.ragas.io) supplies the metrics and MLflow runs the questions, averages the scores and
stores them. No metric calls an LLM: paid judges are out of scope, and the one small local model tried
as a judge, `llama3.2:3b`, was not reliable (see below).

| Metric | What it measures | Questions |
|---|---|---|
| Context recall (Ragas, ID-based) | Share of the expected KB files among the answer's sources | in-scope |
| Context precision (Ragas, ID-based) | Share of the answer's source files that are expected. A lower bound: the expected files are the minimum, others may be relevant too | in-scope |
| Semantic similarity (Ragas) | Cosine similarity of the answer and a reference answer, with the index's embedding model | in-scope |
| Verdict correct | The tool's PASS/FAIL and the exact set of failed rules are the expected ones (a test checks the expected values against the tool) | compliance |
| Abstention correct | Says "could not answer" and cites nothing for an out-of-scope question, and only there | all |

A run that fails, or gives no answer, scores 0.

How to read the semantic similarity:

- It accepts an answer in other words, but **it does not check facts**: a reference answer with "30 days"
  changed to "60 days" still scores 0.99 against the original.
- It drops as answers get longer than the reference (about 35 words). Plain RAG writes 114 words per
  answer and the full workflow 157, covering more documents; both score 0.78. Use it
  to notice a change between two versions of the same workflow, not to rank different ones.
- The embedding model reads 256 tokens, so the end of a longer answer is not scored.

Committed run, 19 questions, 0 failed: [reports/eval/results.md](reports/eval/results.md) with
**`qwen3.5:9b`** on Ollama (an Apple M4):

| | all | single-topic | multi-topic | compliance |
|---|---|---|---|---|
| Context recall | 1.00 | 1.00 | 1.00 | 1.00 |
| Context precision | 0.78 | 0.81 | 0.94 | 0.50 |
| Semantic similarity | 0.78 | 0.81 | 0.79 | 0.71 |
| Verdict correct | 1.00 | – | – | 1.00 |
| Abstention correct | 1.00 | 1.00 | 1.00 | 1.00 |
| Seconds per question | 25.80 | 16.54 | 26.34 | 55.37 |

Conclusions (some describe what an earlier default, `llama3.2:3b`, did; the safeguards they led to are still in place):

- **Retrieval finds the right documents.** The workflow cites every expected file. Precision is
  lowest for compliance questions (0.50), because the workflow adds a document for every evaluated
  rule, and only the main ones are expected.
- **Decomposition is what makes multi-document questions work.** One search over the
  whole question finds 0.75 of the expected files; splitting it into sub-tasks finds all
  of them ([reports/eval/ablation.md](reports/eval/ablation.md)).
- **Tool output should drive retrieval.** Compliance questions retrieve by their wording
  and find only 0.33 of the policies their verdict rests on (plain RAG). The full workflow, which also
  searches the documents behind each evaluated rule (`collect_rule_evidence`), finds all of them.
- **A prompt is tuned to one model.** With the tool-call prompt written for `llama3.2:3b`, `qwen3.5:9b`
  called the compliance tool for none of the 4 compliance questions. The prompt now describes when a
  check is needed instead of warning against calls. Rerun the evaluation after changing the model too.
- **The verdict is only as good as the tool call's arguments.** The rules are deterministic, but
  the LLM chooses the arguments. Adding the `scenario` field to an earlier version of the prompt made
  `llama3.2:3b` read "customer-data chatbot" as internal data, so the demo question was no
  longer checked against DR-01. Rerunning this evaluation caught it, and the prompt now says
  what counts as customer data. This is why the evaluation is rerun after every prompt change.
- **An agentic retry must not lower the bar for relevance.** An early version answered
  "Who won the 2022 FIFA World Cup?" from the AI governance policy: a broadened search
  query was graded against its own generic wording. Grading now always uses the
  question, chunks far from it are rejected before the LLM sees them, and with no
  relevant source the answer is a fixed abstention: asked anyway, `llama3.2:3b` answered
  "Argentina" and cited a file that does not exist.
- **The LLM must not supply facts the user did not state.** Asked "How do I configure a
  Kubernetes horizontal pod autoscaler?", `llama3.2:3b` extracted all three compliance
  parameters (public data, eu-west, third-party API); the tool then judged a plan nobody
  described, and the answer gave "general guidance" instead of abstaining. A parameter
  now counts only when the question mentions it, and all 3 out-of-scope questions
  abstain (2 to 7 s each, no answer call).
- **A 3B model cannot judge faithfulness.** On 9 calibration answers an LLM-judge prompt said
  "no" to 8-9, correct abstentions included, and a variant that lists unsupported statements
  flagged supported ones. The judge was removed: `verify_answer` is a deterministic citation
  check.

## Load-test results

`uv run locust` ([locustfile](benchmarks/loadtest/locustfile.py), settings in `[tool.locust]` in
`pyproject.toml`) sends 100 questions to `POST /ask` of a running API: sampled with replacement
from the evaluation questions (seed 42), 2 concurrent users, no pause between questions. The API
loads the embedding model and the index when it starts; send one question first, so that Ollama has
loaded the LLM too.

Committed run with `qwen3.5:9b`, `OLLAMA_NUM_PARALLEL=4`, on an Apple M4 (24 GB): 100 requests, 0 failures,
0.05 requests/s; latency mean 38.2 s, p50 34.0 s, p95 88.0 s, max 103.4 s (Locust rounds percentiles to two
digits). Main bottleneck: **LLM: `answer`**.

Locust writes [reports/loadtest/report.html](reports/loadtest/report.html) (tables and charts; download it
and open it in a browser) and [reports/loadtest/report_stats.csv](reports/loadtest/report_stats.csv). Their
`LLM` and `search` rows are the calls inside the `/ask` requests, from the timings the API returns. They are
not counted as requests in the "Aggregated" row or the charts. Per question:

| Call | Calls / question | Seconds / question | Share of mean latency (38.2 s) |
|---|---|---|---|
| LLM: `answer` | 0.8 | 18.58 | 49% |
| LLM: `grade_batch` | 1.4 | 10.41 | 27% |
| LLM: `decompose` | 1.0 | 9.89 | 26% |
| LLM: `request_compliance_check` | 0.2 | 2.22 | 6% |
| search: `retrieval` | 2.3 | 0.42 | 1% |
| LLM: `rewrite` | 0.1 | 0.18 | 0.5% |

Sub-tasks run in parallel and their calls are added up, so the shares exceed 100% in total.

Bottleneck analysis:

- Writing the answer is the cost: one call of about 22 s for the questions that get one.
  Retrieval is 1%, so a faster index would not be noticed.
- Fewer calls, not faster calls, is what has worked so far. A query needs 3.5 LLM calls on
  average, and an off-topic question needs no answer call at all.
- Ollama serves one request at a time by default, so parallel sub-tasks and concurrent users
  queue inside it. With `OLLAMA_NUM_PARALLEL=4`, 4 concurrent users got 27% more throughput
  (measured with `llama3.2:3b`), not 4x: the GPU is the ceiling. [reports/loadtest/history.md](reports/loadtest/history.md)
  has those runs and every earlier comparison.

Optimization suggestions:

- **Done: fewer LLM calls, and let Ollama decode in parallel.** Measured with `llama3.2:3b`, the default until then. The latest step skips the compliance-parameter call when the question does not mention all three parameters: 1.0 → 0.2 calls per query, mean latency 12.6 → 11.3 s, throughput 0.159 → 0.178 q/s (+12%). Earlier steps: batch grading, the distance gate, the LLM-free abstention, a tighter decompose prompt and `OLLAMA_NUM_PARALLEL=4`. All measurements are in `reports/loadtest/history.md`.
- **Next: stream the answer and cache it.** The `answer` call is 49% of the mean latency. Streaming its tokens into the UI cuts the perceived wait to the first words; a cache keyed on the normalised question and the index version skips the whole run for repeated demo questions. Beyond that, a larger GPU or a smaller model is the lever: `llama3.2:3b` had a mean latency of 11.0 s in the same test.

## Documentation

| Where | What |
|---|---|
| [docs/architecture/workspace.dsl](docs/architecture/workspace.dsl) | The C4 model in the Structurizr DSL: system context, containers, the components of the API (every workflow and RAG node), the ingestion job and the UI, dynamic views of a question, a workflow run, a RAG run and an ingestion run, and the compose and uv deployments |
| [docs/architecture/docs/](docs/architecture/docs/) | The documentation shown with the diagrams: problem, workflow, RAG subgraph, tools, data integration, LLM, deployment and configuration, evaluation and load test, testing |
| [docs/architecture/decisions/](docs/architecture/decisions/) | 12 architecture decision records (the design decisions above) |
| [docs/hu/README.md](docs/hu/README.md) | Hungarian: each requirement of the task brief, how it is met, and where to find it |

Browse the workspace with the Structurizr viewer, which re-reads the files on every page reload:

```bash
docker compose --profile docs up -d structurizr     # http://localhost:8080; stop: docker compose stop structurizr
```

`tests/packaging/test_docs.py` checks that the workspace names every workflow and RAG node and that the
relative links in the Markdown docs resolve.

## Limitations

- Proof of concept: single user, no authentication, no HA or scaling. Keep port 8501 on
  localhost or behind a firewall.
- The Ollama numbers come from one machine (Apple M4, 24 GB) and one model
  (`qwen3.5:9b`); the 19-question evaluation set is small, and the distance cap and
  prompts were tuned on it, so a held-out set would be needed to confirm the scores.
- No local model has proved a reliable judge of faithfulness (only `llama3.2:3b` was tried), so the
  answer check is citation-only: it finds a missing or invented source, not a wrong statement about a real one. The evaluation has the same gap:
  no metric checks the facts in an answer. A stronger local judge with Ragas' `Faithfulness` would close it.
- The knowledge base is 19 sample documents. Ingestion is incremental and reads Markdown,
  text and PDF, but has no OCR for scanned PDFs and no table extraction.
- The compliance rules cover three structured parameters (data type, hosting region,
  model type) and two scenarios; anything else in a question is not checked.
- The model decides whether a question needs the compliance check, and it can be wrong. A question that mentions
  data, a region and a model without describing a setup ("Which model may we use for customer data in the EU?")
  can get a verdict on a setup the model assumed. In the [model comparison](reports/eval/models.md),
  `qwen3.5:9b` did this for 2 of 24 such
  questions (`llama3.2:3b` for 21) and requested the right check for all 32 questions that did describe a
  setup. The prompt was tuned with those questions, so expect more errors on new ones. The "Agent steps" panel
  shows the arguments it used.
- No conversation memory: each question is answered on its own.
- The container image is CPU-only and not size- or security-hardened.
