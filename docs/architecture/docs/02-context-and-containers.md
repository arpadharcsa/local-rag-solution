# Context and containers

![](embed:SystemContext)

Two kinds of people use the system. The **Engineer** asks questions in the browser. The **Maintainer** runs
the stack, re-ingests the knowledge base after editing it, and runs the evaluation and the load test.

![](embed:Containers)

| Container | Code | Role |
|---|---|---|
| Streamlit UI | `packages/ui` (`govassist.ui`) | The chat page. It talks HTTP to the API only and imports no backend code, so its image holds neither torch nor Chroma. |
| API | `packages/api` (`govassist.api`) + `packages/core` | FastAPI over the LangGraph workflow: the RAG subgraph, the two tools, the LLM client. |
| Ingestion job | `packages/ingest` (`govassist.ingest`) + `packages/core` | A one-shot job that brings the vector index up to date with `data/kb`. |
| Vector index | `.chroma/` (volume `chroma_data` in compose) | A Chroma collection `kb_chunks` (cosine space) plus `records.sqlite`, the record manager's chunk hashes. |
| Knowledge base | `data/kb/` | The 19 Markdown documents. |
| Ollama | `ollama/ollama` | The local LLM server (default `qwen3.5:9b`). |
| Evaluation | `benchmarks/eval` | 19 questions through the workflow in-process; Ragas metrics; runs stored in MLflow. |
| Load test | `benchmarks/loadtest` | Locust, 100 questions against `POST /ask`. |
| MLflow store / UI | `.mlflow/`, compose service `mlflow` | Evaluation runs and their traces; an optional read-only viewer. |

## The packages

The repository is a uv workspace with four packages under `packages/`, all in the namespace package
`govassist`. They share one `uv.lock`.

| Package | Module | Contents |
|---|---|---|
| `govassist-core` | `govassist.core` | `config` (settings), `timing`, `embeddings`, `vector_index` (the `VectorIndex` port), `chroma_index` (its adapter), `store` (factory, search, warm-up) |
| `govassist-ingest` | `govassist.ingest` | `sources`, `loaders`, `documents`, `markdown`, `chunking`, `pipeline`, `cli` |
| `govassist-api` | `govassist.api` | `server`, `workflow/`, `rag/`, `tools/` (`knowledge_retrieval/`, `compliance/`), `llm`, `prompts/`, `state` |
| `govassist-ui` | `govassist.ui` | `app`, `timeline`, `client` |

Ingestion, backend and frontend change for different reasons: ingestion runs when the knowledge base
changes, the API serves questions, and the UI only renders. Running ingestion as its own compose job means
the index is written once, before the API starts, rather than by whichever server starts first. See the
decision "Three deployables from one uv workspace".

## The HTTP API

| Endpoint | Returns |
|---|---|
| `GET /health` | `{"status": "ok", "index": true}`; 503 until the index exists |
| `GET /llm` | the model in use, or 503 with the reason it is unavailable (Ollama unreachable, model not pulled) |
| `POST /ask` | the final workflow state plus `timings` and `call_counts`; 503 while the model or the index is missing |
| `POST /ask/stream` | NDJSON: one `update` line per node run (exactly the `workflow.stream()` events), then `end`, or an `error` line naming the failed node |

Interactive API docs are served at `/docs`.

![](embed:AskQuestion)
