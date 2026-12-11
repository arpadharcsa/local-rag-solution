# GovAssist images: one Dockerfile, one target per component (docker-compose.yml builds them all).
#   ingest  one-shot job: builds or updates the knowledge-base index (data/kb -> /app/.chroma)
#   api     FastAPI backend on :8000: workflow, RAG subgraph, compliance tool
#   ui      Streamlit frontend on :8501 (the default target); reaches the API at GOVASSIST_API_URL
#
#   docker compose up -d --build                           # all three, see docker-compose.yml
#   docker build --target api -t govassist-api .           # one image
#   docker build -t govassist .                            # the ui image (last stage)
#
# Dependencies come from uv.lock (uv sync --frozen): CPU-only torch on Linux, no dev tools.
ARG PYTHON_IMAGE=python:3.13-slim

FROM ghcr.io/astral-sh/uv:0.9.14 AS uv

# ---------------------------------------------------------------------------- base
FROM ${PYTHON_IMAGE} AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
# The workspace manifests only: the third-party layer below is rebuilt when they or the
# lock change, not when the code does.
COPY pyproject.toml uv.lock ./
COPY packages/core/pyproject.toml packages/core/
COPY packages/ingest/pyproject.toml packages/ingest/
COPY packages/api/pyproject.toml packages/api/
COPY packages/ui/pyproject.toml packages/ui/

# ------------------------------------------------- backend: core + ingest + api (torch, Chroma)
FROM base AS backend
ENV HF_HOME=/opt/hf-cache \
    ANONYMIZED_TELEMETRY=False \
    GOVASSIST_KB_DIR=/app/data/kb \
    GOVASSIST_CHROMA_DIR=/app/.chroma \
    LLM_PROVIDER=ollama \
    LLM_MODEL=llama3.2:3b \
    OLLAMA_BASE_URL=http://host.docker.internal:11434
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-workspace --package govassist-api --package govassist-ingest
# Bake the embedding model into the image: no download at runtime.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1
COPY packages/core/ packages/core/
COPY packages/ingest/ packages/ingest/
COPY packages/api/ packages/api/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --package govassist-api --package govassist-ingest

# ------------------------------------------------------------------------- ingest (job)
FROM backend AS ingest
COPY data/ data/
# Incremental: only new, changed and removed files are embedded, so re-running is cheap.
CMD ["python", "-m", "govassist.ingest"]

# ---------------------------------------------------------------------------------- api
FROM backend AS api
COPY eval/ eval/
COPY loadtest/ loadtest/
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=5 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8000/health', timeout=3)"]
CMD ["uvicorn", "govassist.api.server:app", "--host", "0.0.0.0", "--port", "8000"]

# ----------------------------------------------------------------------------------- ui
FROM base AS ui
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    GOVASSIST_API_URL=http://api:8000
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-workspace --package govassist-ui
COPY packages/ui/ packages/ui/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --package govassist-ui
COPY .streamlit/ .streamlit/
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=5 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health', timeout=3)"]
CMD ["govassist-ui", "--server.port", "8501", "--server.address", "0.0.0.0", "--server.headless", "true"]
