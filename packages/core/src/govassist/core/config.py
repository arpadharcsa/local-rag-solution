"""Central configuration: the operator settings (:class:`Settings`) and the fixed constants.

Every setting an operator or a test may override is a field of :class:`Settings`, read from a
``GOVASSIST_<FIELD>`` environment variable or from a ``.env`` file in the working directory
(a real environment variable wins). ``.env.example`` at the repository root lists them all.

:func:`get_settings` reads them anew on every call (not once at import time), so
``monkeypatch.setenv`` and the ablation's switches in ``benchmarks/eval/ablation.py`` take
effect immediately. A value the application cannot use raises :class:`ConfigError` naming the
variable, instead of being replaced by the default without a word.

The constants below :class:`Settings` are tuning values of the algorithms, not settings: no
operator should need to change them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_PREFIX = "GOVASSIST_"
_OFF_WORDS = frozenset({"0", "false", "off", "no"})


class ConfigError(ValueError):
    """An environment variable holds a value the application cannot use."""


class Settings(BaseSettings):
    """The operator settings; each field ``x`` is read from ``GOVASSIST_X``."""

    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",  # .env may hold variables for other tools (docker compose, Ollama)
        frozen=True,
    )

    # --- Paths --------------------------------------------------------------
    kb_dir: Path = Field(
        default_factory=lambda: Path.cwd() / "data" / "kb",
        description="Knowledge-base folder (default: <cwd>/data/kb).",
    )
    chroma_dir: Path = Field(
        default_factory=lambda: Path.cwd() / ".chroma",
        description="Vector-index folder (default: <cwd>/.chroma).",
    )

    # --- LLM ----------------------------------------------------------------
    llm_model: str = Field(default="llama3.2:3b", description="Ollama model name.")
    ollama_base_url: str = Field(default="http://localhost:11434", description="Ollama server address.")
    llm_request_timeout: float = Field(default=120.0, ge=1.0, description="Seconds one Ollama completion may take.")

    # --- RAG grading --------------------------------------------------------
    grade_mode: Literal["batch", "per_chunk"] = Field(
        default="batch",
        description="batch: one LLM call grades all retrieved chunks; per_chunk: one LLM call per chunk.",
    )
    # Loose on purpose: the farthest relevant chunk in the evaluation set is at 0.62,
    # off-topic questions (football, Kubernetes) have no chunk closer than 0.79.
    grade_max_distance: float | None = Field(
        default=0.75,
        ge=0.0,
        le=2.0,
        description=(
            "A chunk farther than this cosine distance (0-2) from the question is irrelevant "
            "without an LLM call; off (or 0) grades every chunk."
        ),
    )
    max_rewrites: int = Field(default=2, ge=0, le=5, description="Query rewrites inside the RAG subgraph (0-5).")

    # --- Ablation switches --------------------------------------------------
    # All on by default; they exist so benchmarks/eval/ablation.py can measure what each
    # agentic step contributes.
    decompose: bool = Field(default=True, description="Split the question into sub-tasks (off: one sub-task).")
    extra_search: bool = Field(default=True, description="One broadened extra search for an empty sub-task.")
    rule_evidence: bool = Field(
        default=True, description="Retrieve the documents behind the evaluated compliance rules."
    )
    verify_answer: bool = Field(
        default=True, description="Check the answer against its sources, rewrite it once if not."
    )
    # Off by default: llama3.2:3b rejected 8 of 9 calibration answers, correct abstentions
    # included (README).
    verify_judge: bool = Field(default=False, description="The LLM judge inside verify_answer.")

    @model_validator(mode="before")
    @classmethod
    def _strip_strings(cls, data: Any) -> Any:  # noqa: ANN401 - pydantic hands over the raw input
        """Trim whitespace from every raw value; a blank one means unset."""
        if not isinstance(data, dict):
            return data
        stripped = {key: value.strip() if isinstance(value, str) else value for key, value in data.items()}
        return {key: value for key, value in stripped.items() if value != ""}

    @field_validator("grade_mode", mode="before")
    @classmethod
    def _lowercase_grade_mode(cls, value: object) -> object:
        return value.lower() if isinstance(value, str) else value

    @field_validator("grade_max_distance", mode="before")
    @classmethod
    def _off_word_disables_the_gate(cls, value: object) -> object:
        if isinstance(value, str) and value.lower() in _OFF_WORDS:
            return None
        return value

    @field_validator("grade_max_distance")
    @classmethod
    def _zero_disables_the_gate(cls, value: float | None) -> float | None:
        return value or None  # a cap of 0.0 would reject every chunk: it means "off" as "0" does

    @field_validator("ollama_base_url")
    @classmethod
    def _no_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")


def get_settings() -> Settings:
    """The settings as the environment and ``.env`` give them now.

    Raises :class:`ConfigError` naming every variable whose value cannot be used.
    """
    try:
        return Settings()
    except ValidationError as exc:
        problems = "; ".join(_describe(error) for error in exc.errors())
        raise ConfigError(problems) from None


def _describe(error: Any) -> str:  # noqa: ANN401 - pydantic_core.ErrorDetails is a TypedDict
    variable = ENV_PREFIX + "_".join(str(part) for part in error["loc"]).upper()
    return f"{variable}: {error['msg']} (got {error['input']!r})"


# --- Fixed constants (not settable) -----------------------------------------
# Knowledge base / index
COLLECTION_NAME = "kb_chunks"  # Chroma requires >= 3 chars, so not plain "kb"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBED_BATCH_SIZE = 64  # chunks embedded and written per batch during ingestion
CHUNK_MAX_CHARS = 800
CHUNK_OVERLAP_CHARS = 80
DOC_TYPE_BY_FOLDER = {
    "adr": "adr",
    "runbook": "runbook",
    "runbooks": "runbook",
    "policy": "policy",
    "policies": "policy",
}
DEFAULT_DOC_TYPE = "policy"

# Main workflow
MAX_SUBTASKS = 4  # a question is split into at most this many research sub-tasks

# RAG subgraph
TOP_K = 4

# LLM
OLLAMA_PING_TIMEOUT_SECONDS = 2
