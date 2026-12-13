# syntax=docker/dockerfile:1
# GovAssist images: one Dockerfile, one target per component (docker-compose.yml builds them all).
#   ingest  one-shot job: builds or updates the knowledge-base index (data/kb -> /app/.chroma)
#   api     FastAPI backend on :8000: workflow, RAG subgraph, compliance tool
#   ui      Streamlit frontend on :8501 (the default target); reaches the API at GOVASSIST_API_URL
#
#   docker compose up -d --build                           # all three, see docker-compose.yml
#   docker build --target api -t govassist-api .           # one image
#   docker build -t govassist .                            # the ui image (last stage)
#
# Build stages resolve uv.lock into /opt/venv (CPU-only torch on Linux, no dev tools). The
# runtime stages get that environment and nothing else: no uv, no build cache, no sources,
# and they run as a non-root user.

# Base images are pinned by digest (Dependabot proposes updates): a tag can be re-pointed
# upstream, and a rebuild must not silently pick up a different OS or toolchain.
ARG PYTHON_IMAGE=python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.9.14@sha256:fef8e5fb8809f4b57069e919ffcd1529c92b432a2c8d8ad1768087b0b018d840

FROM ${UV_IMAGE} AS uv

# ── Build: the locked environment, per component ─────────────────────────────────────
FROM ${PYTHON_IMAGE} AS build
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /src
# The workspace manifests only: the third-party layer below is rebuilt when they or the
# lock change, not when the code does.
COPY pyproject.toml uv.lock .python-version ./
COPY packages/core/pyproject.toml packages/core/
COPY packages/ingest/pyproject.toml packages/ingest/
COPY packages/api/pyproject.toml packages/api/
COPY packages/ui/pyproject.toml packages/ui/

FROM build AS build-backend
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-workspace --package govassist-api --package govassist-ingest
# Bake the embedding model (govassist.core.config.EMBEDDING_MODEL) into the image. The
# runtime is offline (HF_HUB_OFFLINE), so a mismatch fails at start-up instead of downloading.
RUN HF_HOME=/opt/hf-cache /opt/venv/bin/python -c \
    "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
COPY packages/core/ packages/core/
COPY packages/ingest/ packages/ingest/
COPY packages/api/ packages/api/
# --no-editable: the packages are installed into the environment, which no longer needs /src.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --package govassist-api --package govassist-ingest
COPY data/ /kb-data/
# The host's umask decides the permissions COPY brings in (a strict one leaves files
# unreadable to the non-root runtime user). Set them here so the image is the same
# whatever machine built it.
RUN chmod -R u=rwX,go=rX /opt/venv /opt/hf-cache /kb-data

FROM build AS build-ui
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-workspace --package govassist-ui
COPY packages/ui/ packages/ui/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --package govassist-ui
RUN chmod -R u=rwX,go=rX /opt/venv

# ── Runtime: the environment only, as a non-root user ────────────────────────────────
FROM ${PYTHON_IMAGE} AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /home/app --create-home app
WORKDIR /app

FROM runtime AS backend
ENV HF_HOME=/opt/hf-cache \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    ANONYMIZED_TELEMETRY=False \
    GOVASSIST_KB_DIR=/app/data/kb \
    GOVASSIST_RULES_FILE=/app/data/rules/compliance-rules.yaml \
    GOVASSIST_CHROMA_DIR=/app/.chroma \
    GOVASSIST_OLLAMA_BASE_URL=http://ollama:11434
COPY --from=build-backend /opt/venv /opt/venv
COPY --from=build-backend /opt/hf-cache /opt/hf-cache
# The only folder the backend writes to. Created owned by the runtime user, so the named
# volume mounted there takes that ownership on first use.
RUN mkdir -p /app/.chroma && chown app:app /app/.chroma
USER app

# ------------------------------------------------------------------------- ingest (job)
FROM backend AS ingest
COPY --from=build-backend /kb-data/ /app/data/
# Incremental: only new, changed and removed files are embedded, so re-running is cheap.
CMD ["python", "-m", "govassist.ingest"]

# ---------------------------------------------------------------------------------- api
FROM backend AS api
# The compliance rules only; the knowledge base reaches the API through the index.
COPY --from=build-backend /kb-data/rules/ /app/data/rules/
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=5 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8000/health', timeout=3)"]
CMD ["uvicorn", "govassist.api.server:app", "--host", "0.0.0.0", "--port", "8000"]

# ----------------------------------------------------------------------------------- ui
FROM runtime AS ui
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    GOVASSIST_API_URL=http://api:8000
COPY --from=build-ui /opt/venv /opt/venv
USER app
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=5 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health', timeout=3)"]
CMD ["govassist-ui", "--server.port", "8501", "--server.address", "0.0.0.0", "--server.headless", "true"]
