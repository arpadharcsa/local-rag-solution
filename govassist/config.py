"""Central configuration: paths, constants and environment-driven settings.

Everything that a test or the demo operator may need to override is read from the
environment at call time (not import time), so ``monkeypatch.setenv`` works.

Environment variables
---------------------
``LLM_PROVIDER``        ``ollama`` (default) or ``dummy``
``LLM_MODEL``           Ollama model name, default ``llama3.2:3b``
``OLLAMA_BASE_URL``     default ``http://localhost:11434``
``LLM_REQUEST_TIMEOUT`` seconds for one Ollama completion, default 120
``GOVASSIST_KB_DIR``    knowledge-base folder, default ``<repo>/data/kb``
``GOVASSIST_CHROMA_DIR`` index folder, default ``<cwd>/.chroma``
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# --- Knowledge base / index -------------------------------------------------
COLLECTION_NAME = "kb_chunks"  # Chroma requires >= 3 chars, so not plain "kb"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHUNK_MAX_CHARS = 800
CHUNK_TARGET_MIN_CHARS = 500  # greedy packing aims for 500-800 chars per chunk
CHUNK_OVERLAP_CHARS = 80
METADATA_KEYS = ("source", "doc_type", "title", "section")
DOC_TYPE_BY_FOLDER = {"adr": "adr", "runbooks": "runbook", "runbook": "runbook", "policies": "policy", "policy": "policy"}

# --- RAG subgraph -----------------------------------------------------------
TOP_K = 4
MAX_REWRITES = 2
# Dummy-mode grader: a chunk is relevant when its cosine distance to the query is
# at most this value. Tuned on the sample KB with all-MiniLM-L6-v2 (see tests).
DUMMY_RELEVANCE_MAX_DISTANCE = 0.60

# --- LLM --------------------------------------------------------------------
DEFAULT_LLM_MODEL = "llama3.2:3b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_PING_TIMEOUT_SECONDS = 2


def kb_dir() -> Path:
    return Path(os.environ.get("GOVASSIST_KB_DIR") or REPO_ROOT / "data" / "kb")


def chroma_dir() -> Path:
    return Path(os.environ.get("GOVASSIST_CHROMA_DIR") or Path.cwd() / ".chroma")


def llm_provider() -> str:
    return (os.environ.get("LLM_PROVIDER") or "ollama").strip().lower()


def llm_model() -> str:
    return os.environ.get("LLM_MODEL") or DEFAULT_LLM_MODEL


def ollama_base_url() -> str:
    return (os.environ.get("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL).rstrip("/")


def llm_request_timeout() -> float:
    try:
        return float(os.environ.get("LLM_REQUEST_TIMEOUT") or 120)
    except ValueError:
        return 120.0
