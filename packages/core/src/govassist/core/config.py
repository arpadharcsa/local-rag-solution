"""Central configuration: paths, constants and environment-driven settings.

Everything that a test or the demo operator may need to override is read from the
environment at call time (not import time), so ``monkeypatch.setenv`` works. A value the
application cannot use raises :class:`ConfigError` naming the variable, instead of being
replaced by the default without a word.

Environment variables
---------------------
``LLM_MODEL``              Ollama model name, default ``llama3.2:3b``
``OLLAMA_BASE_URL``        default ``http://localhost:11434``
``LLM_REQUEST_TIMEOUT``    seconds for one Ollama completion, default 120
``GRADE_MODE``             ``batch`` (default: one LLM call grades all retrieved chunks) or
                           ``per_chunk`` (one LLM call per chunk)
``GRADE_MAX_DISTANCE``     a chunk farther than this cosine distance (0-2) from
                           the question is irrelevant without an LLM call, default 0.75;
                           ``off`` grades every chunk
``VERIFY_JUDGE``           the LLM judge inside ``verify_answer``, default ``off``
``GOVASSIST_KB_DIR``       knowledge-base folder, default ``<cwd>/data/kb``
``GOVASSIST_CHROMA_DIR``   index folder, default ``<cwd>/.chroma``

Ablation switches (all on by default; ``0``/``false``/``off``/``no`` turns one off). They
exist so ``benchmarks/eval/ablation.py`` can measure what each agentic step contributes:

``DECOMPOSE``              split the question into sub-tasks (off: the question is one sub-task)
``MAX_REWRITES``           query rewrites inside the RAG subgraph (0-5), default 2 (0 = none)
``EXTRA_SEARCH``           one broadened extra search for an empty sub-task
``RULE_EVIDENCE``          retrieve the documents behind the evaluated compliance rules
``VERIFY_ANSWER``          check the answer against its sources, rewrite it once if unsupported
"""

from __future__ import annotations

import math
import os
from pathlib import Path

# --- Knowledge base / index -------------------------------------------------
COLLECTION_NAME = "kb_chunks"  # Chroma requires >= 3 chars, so not plain "kb"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBED_BATCH_SIZE = 64  # chunks embedded and written per Chroma call during ingestion
CHUNK_MAX_CHARS = 800
CHUNK_TARGET_MIN_CHARS = 500  # greedy packing aims for 500-800 chars per chunk
CHUNK_OVERLAP_CHARS = 80
METADATA_KEYS = ("source", "doc_type", "title", "section")
DOC_TYPE_BY_FOLDER = {
    "adr": "adr",
    "runbook": "runbook",
    "runbooks": "runbook",
    "policy": "policy",
    "policies": "policy",
}
DEFAULT_DOC_TYPE = "policy"

# --- Main workflow ----------------------------------------------------------
MAX_SUBTASKS = 4  # a question is split into at most this many research sub-tasks

# --- RAG subgraph -----------------------------------------------------------
TOP_K = 4
MAX_REWRITES = 2
MAX_REWRITES_LIMIT = 5
GRADE_MODES = ("batch", "per_chunk")
MAX_COSINE_DISTANCE = 2.0
# Grading gate: a chunk farther than this from the question is irrelevant without an LLM
# call. Loose on purpose: the farthest relevant chunk in the evaluation set is at 0.62,
# off-topic questions (football, Kubernetes) have no chunk closer than 0.79.
LLM_GRADE_MAX_DISTANCE = 0.75

# --- LLM --------------------------------------------------------------------
DEFAULT_LLM_MODEL = "llama3.2:3b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_LLM_REQUEST_TIMEOUT_SECONDS = 120.0
OLLAMA_PING_TIMEOUT_SECONDS = 2

_OFF_VALUES = frozenset({"0", "false", "off", "no"})


class ConfigError(ValueError):
    """An environment variable holds a value the application cannot use."""


# --- Paths ------------------------------------------------------------------
def kb_dir() -> Path:
    """The knowledge-base folder (``GOVASSIST_KB_DIR``)."""
    return Path(_env("GOVASSIST_KB_DIR") or Path.cwd() / "data" / "kb")


def chroma_dir() -> Path:
    """The vector-index folder (``GOVASSIST_CHROMA_DIR``)."""
    return Path(_env("GOVASSIST_CHROMA_DIR") or Path.cwd() / ".chroma")


# --- LLM --------------------------------------------------------------------
def llm_model() -> str:
    """``LLM_MODEL``: the Ollama model name."""
    return _env("LLM_MODEL") or DEFAULT_LLM_MODEL


def ollama_base_url() -> str:
    """``OLLAMA_BASE_URL`` without a trailing slash."""
    return (_env("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL).rstrip("/")


def llm_request_timeout() -> float:
    """``LLM_REQUEST_TIMEOUT``: seconds one Ollama completion may take."""
    return _float_setting("LLM_REQUEST_TIMEOUT", DEFAULT_LLM_REQUEST_TIMEOUT_SECONDS, low=1.0, high=math.inf)


# --- RAG grading ------------------------------------------------------------
def grade_mode() -> str:
    """``GRADE_MODE``: ``batch`` or ``per_chunk``."""
    mode = (_env("GRADE_MODE") or GRADE_MODES[0]).lower()
    if mode not in GRADE_MODES:
        raise ConfigError(f"GRADE_MODE must be one of {', '.join(GRADE_MODES)}, got {mode!r}")
    return mode


def llm_grade_max_distance() -> float | None:
    """``GRADE_MAX_DISTANCE`` (0-2), default :data:`LLM_GRADE_MAX_DISTANCE`; ``None``: no gate."""
    if _env("GRADE_MAX_DISTANCE").lower() in _OFF_VALUES:
        return None
    distance = _float_setting("GRADE_MAX_DISTANCE", LLM_GRADE_MAX_DISTANCE, low=0.0, high=MAX_COSINE_DISTANCE)
    return distance or None  # a cap of 0.0 would reject every chunk: it means "off" as "0" does


def max_rewrites() -> int:
    """``MAX_REWRITES`` (0-5), default :data:`MAX_REWRITES`."""
    raw = _env("MAX_REWRITES")
    if not raw:
        return MAX_REWRITES
    try:
        rewrites = int(raw)
    except ValueError:
        raise ConfigError(f"MAX_REWRITES must be a whole number, got {raw!r}") from None
    return int(_in_range("MAX_REWRITES", rewrites, low=0, high=MAX_REWRITES_LIMIT))


# --- Ablation switches ------------------------------------------------------
def decompose_enabled() -> bool:
    """``DECOMPOSE``: split the question into sub-tasks."""
    return _switch("DECOMPOSE", default=True)


def extra_search_enabled() -> bool:
    """``EXTRA_SEARCH``: search an empty sub-task once more with a broadened query."""
    return _switch("EXTRA_SEARCH", default=True)


def rule_evidence_enabled() -> bool:
    """``RULE_EVIDENCE``: retrieve the documents behind the evaluated compliance rules."""
    return _switch("RULE_EVIDENCE", default=True)


def verify_answer_enabled() -> bool:
    """``VERIFY_ANSWER``: check the answer against its sources."""
    return _switch("VERIFY_ANSWER", default=True)


def verify_judge_enabled() -> bool:
    """``VERIFY_JUDGE``: the LLM judge inside ``verify_answer``.

    Off by default: llama3.2:3b rejected 8 of 9 calibration answers, correct abstentions
    included (README).
    """
    return _switch("VERIFY_JUDGE", default=False)


# --- Parsing helpers --------------------------------------------------------
def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def _switch(name: str, default: bool) -> bool:
    raw = _env(name).lower()
    if not raw:
        return default
    return raw not in _OFF_VALUES


def _float_setting(name: str, default: float, low: float, high: float) -> float:
    raw = _env(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from None
    return _in_range(name, value, low, high)


def _in_range(name: str, value: float, low: float, high: float) -> float:
    if not low <= value <= high:
        raise ConfigError(f"{name} must be between {low:g} and {high:g}, got {value:g}")
    return value
