# Deployment and configuration

## Docker Compose

![](embed:DeploymentCompose)

```bash
docker compose up -d --build                       # the stack; UI on http://localhost:8501
docker compose run --rm ingest                     # after editing data/kb
docker compose up -d --build api                   # after editing data/rules
docker compose --profile analytics up -d mlflow    # optional: evaluation runs on http://localhost:5001
docker compose --profile docs up -d structurizr    # optional: this documentation on http://localhost:8080
```

One `Dockerfile` builds a target per deployable (`ingest`, `api`, `ui`) from `uv.lock`. Two services run
the pinned `ollama/ollama` image.

| Service | Image | Role |
|---|---|---|
| `ollama` | `ollama/ollama` | The LLM server, on the compose network only; `OLLAMA_NUM_PARALLEL=4`; models in the volume `ollama_data` |
| `ollama-pull` | `ollama/ollama` | One-shot job: pulls `GOVASSIST_LLM_MODEL` (default `qwen3.5:9b`, about 6.6 GB) |
| `ingest` | target `ingest` | One-shot job: builds or updates the index in the volume `chroma_data`; the knowledge base is baked into the image |
| `api` | target `api` | FastAPI on `:8000`, compose network only; starts once `ingest` and `ollama-pull` succeeded; the compliance rules are baked into the image |
| `ui` | target `ui` | Streamlit on `:8501`; starts once the API is healthy |
| `mlflow` | `ghcr.io/mlflow/mlflow` | Profile `analytics`: read-only viewer of `.mlflow/` on `127.0.0.1:5001` |
| `structurizr` | `structurizr/structurizr` | Profile `docs`: serves this workspace (`docs/architecture`) on `127.0.0.1:8080` |

Build and runtime choices:

- **Small, reproducible images.** Build stages resolve `uv.lock` into `/opt/venv`, with CPU-only torch on
  Linux. The runtime stages get that environment only: no uv, no sources, no build cache. Base images are
  pinned by digest, and Dependabot proposes updates.
- **No runtime downloads.** The embedding model is baked into the backend images, and the runtime is
  offline (`HF_HUB_OFFLINE=1`).
- **Hardened app containers.** The app containers run as a non-root user with a read-only root
  filesystem, no Linux capabilities and no privilege escalation. They write only to the index volume and
  `/tmp`.
- **Healthchecks in the images**, so compose and a plain `docker run` share them.
- **No telemetry.** Chroma, Streamlit and MLflow telemetry are off.

The images are CPU-only: on a Mac the `ollama` container has no GPU, so answers are slower than with a
native Ollama. The benchmark numbers were measured with a native Ollama.

## Local (uv)

![](embed:DeploymentLocal)

```bash
uv sync
uv run python -m govassist.ingest                     # builds ./.chroma; re-runs are incremental
uv run uvicorn govassist.api.server:app --port 8000   # http://localhost:8000/docs
uv run govassist-ui                                   # http://localhost:8501
```

These commands expect a native Ollama with the model pulled (`OLLAMA_NUM_PARALLEL=4 ollama serve`,
`ollama pull qwen3.5:9b`).

## Configuration

Every setting is a `GOVASSIST_*` environment variable or a line in `.env`; a real environment variable
wins. The fields of `Settings` (`govassist.core.config`) and `UiSettings` (`govassist.ui.client`) define
the names, types and ranges, and `.env.example` lists them all. A packaging test checks that the list
matches. A value outside its range stops the API or the ingestion with an error naming the variable. Both
log the settings in effect at start-up.

| Variable | Default | Meaning |
|---|---|---|
| `GOVASSIST_KB_DIR` | `data/kb` | knowledge-base folder |
| `GOVASSIST_RULES_FILE` | `data/rules/compliance-rules.yaml` | compliance rules |
| `GOVASSIST_CHROMA_DIR` | `.chroma` | index folder |
| `GOVASSIST_LLM_MODEL` | `qwen3.5:9b` | Ollama model; must support tool calling |
| `GOVASSIST_OLLAMA_BASE_URL` | `http://localhost:11434` (compose: `http://ollama:11434`) | Ollama address |
| `GOVASSIST_LLM_REQUEST_TIMEOUT` | `120` | seconds per completion |
| `GOVASSIST_GRADE_MAX_DISTANCE` | `0.75` | distance gate before LLM grading; `off` grades every chunk |
| `GOVASSIST_MAX_REWRITES` | `2` | query rewrites per RAG run (0-5) |
| `GOVASSIST_DECOMPOSE`, `GOVASSIST_RULE_EVIDENCE`, `GOVASSIST_VERIFY_ANSWER` | `on` | ablation switches for the evaluation; leave them on |
| `GOVASSIST_API_URL` | `http://localhost:8000` | the UI's backend address |

Fixed constants (`TOP_K=4`, `MAX_SUBTASKS=4`, `MAX_ANSWER_DRAFTS=2`, chunk size, embedding model) are in
`govassist.core.config`, not settable.
