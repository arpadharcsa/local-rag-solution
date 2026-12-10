"""Central configuration: paths, constants and environment-driven settings.

Everything that a test or the demo operator may need to override is read from the
environment at call time (not import time), so ``monkeypatch.setenv`` works.

Environment variables
---------------------
``LLM_PROVIDER``        ``ollama`` (default) or ``dummy``
``LLM_MODEL``           Ollama model name, default ``llama3.2:3b``
``OLLAMA_BASE_URL``     default ``http://localhost:11434``
``LLM_REQUEST_TIMEOUT`` seconds for one Ollama completion, default 120
``OLLAMA_REPROBE_SECONDS`` after falling back to the dummy LLM because Ollama was not
                        ready, probe it again after this many seconds, default 30
``GRADE_MODE``          ``batch`` (default: one LLM call grades all retrieved chunks) or
                        ``per_chunk`` (one LLM call per chunk); ollama mode only

Ablation switches (all on by default; ``0``/``false``/``off``/``no`` turns one off). They
exist so ``eval/ablation.py`` can measure what each agentic step contributes:

``DECOMPOSE``           split the question into sub-tasks (off: the question is one sub-task)
``MAX_REWRITES``        query rewrites inside the RAG subgraph, default 2 (0 = none)
``EXTRA_SEARCH``        one broadened extra search for an empty sub-task
``RULE_EVIDENCE``       retrieve the documents behind the evaluated compliance rules
``VERIFY_ANSWER``       check the answer against its sources, rewrite it once if unsupported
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
DOC_TYPE_BY_FOLDER = {
    "adr": "adr", "runbooks": "runbook", "runbook": "runbook", "policies": "policy", "policy": "policy",
}

# --- RAG subgraph -----------------------------------------------------------
TOP_K = 4
MAX_REWRITES = 2
# Dummy-mode grader: a chunk is relevant when its cosine distance to the query is
# at most this value. Tuned on the sample KB with all-MiniLM-L6-v2 (see tests).
DUMMY_RELEVANCE_MAX_DISTANCE = 0.60

# LLM-mode gate: a chunk farther than this from the question is irrelevant without an LLM
# call. Loose on purpose: the farthest relevant chunk in the evaluation set is at 0.62,
# off-topic questions (football, Kubernetes) have no chunk closer than 0.79.
LLM_GRADE_MAX_DISTANCE = 0.75

# --- LLM --------------------------------------------------------------------
DEFAULT_LLM_MODEL = "llama3.2:3b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_PING_TIMEOUT_SECONDS = 2
DEFAULT_OLLAMA_REPROBE_SECONDS = 30.0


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


GRADE_MODES = ("batch", "per_chunk")


def llm_grade_max_distance() -> float | None:
    """``GRADE_MAX_DISTANCE`` (0-2), default :data:`LLM_GRADE_MAX_DISTANCE`; ``off``: no gate."""
    raw = (os.environ.get("GRADE_MAX_DISTANCE") or "").strip().lower()
    if raw in _OFF:
        return None
    try:
        value = float(raw) if raw else LLM_GRADE_MAX_DISTANCE
    except ValueError:
        return LLM_GRADE_MAX_DISTANCE
    return value if 0 < value <= 2 else LLM_GRADE_MAX_DISTANCE


def grade_mode() -> str:
    mode = (os.environ.get("GRADE_MODE") or "batch").strip().lower()
    return mode if mode in GRADE_MODES else "batch"


_OFF = {"0", "false", "off", "no"}


def _switch(name: str) -> bool:
    return (os.environ.get(name) or "on").strip().lower() not in _OFF


def decompose_enabled() -> bool:
    return _switch("DECOMPOSE")


def extra_search_enabled() -> bool:
    return _switch("EXTRA_SEARCH")


def rule_evidence_enabled() -> bool:
    return _switch("RULE_EVIDENCE")


def verify_answer_enabled() -> bool:
    return _switch("VERIFY_ANSWER")


def verify_judge_enabled() -> bool:
    """``VERIFY_JUDGE``: the LLM judge inside ``verify_answer``. Off by default: llama3.2:3b
    rejected 8 of 9 calibration answers, correct abstentions included (README)."""
    return (os.environ.get("VERIFY_JUDGE") or "off").strip().lower() not in _OFF


def max_rewrites() -> int:
    """``MAX_REWRITES`` from the environment (0-5), default :data:`MAX_REWRITES`."""
    try:
        return min(max(int(os.environ.get("MAX_REWRITES") or MAX_REWRITES), 0), 5)
    except ValueError:
        return MAX_REWRITES


def ollama_reprobe_seconds() -> float:
    try:
        return max(float(os.environ.get("OLLAMA_REPROBE_SECONDS") or DEFAULT_OLLAMA_REPROBE_SECONDS), 0.0)
    except ValueError:
        return DEFAULT_OLLAMA_REPROBE_SECONDS
