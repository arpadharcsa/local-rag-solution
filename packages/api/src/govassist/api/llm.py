r"""Single LLM abstraction used by every graph node: a local model served by Ollama.

``get_llm()`` returns a :class:`BaseLLM`::

    llm.model                     # the Ollama model name
    llm.invoke(prompt_kind, text) # -> str

``prompt_kind`` is a :data:`PromptKind`: ``grade, grade_batch, rewrite, decompose, extract_params,
answer, judge``. Each kind has one :class:`PromptSpec` in :data:`PROMPTS`.

Prompt conventions (callers pass plain data; the Ollama client adds the instructions):

* ``grade``          ``"Question: ...\nChunk: ..."``  -> ``yes`` / ``no``
* ``grade_batch``    ``"Question: ...\n\nChunk 1 (...): ...\n\nChunk 2 ..."`` -> JSON list of
                     ``"yes"`` / ``"no"``, one per chunk, in order
* ``rewrite``        the current search query         -> a better query
* ``decompose``      the user question                -> JSON list of 1-4 sub-task strings
* ``extract_params`` the user question                -> JSON object with ``data_type``,
                     ``hosting_region``, ``model_type`` (``null`` when not determinable)
* ``answer``         free text built from the retrieved chunks and the compliance result
* ``judge``          ``"Question: ...\n\nSources:\n- [file – section] text\n...\n\nAnswer: ..."``
                     -> ``yes`` when the answer is faithful to the sources, else ``no``

When Ollama is unreachable (2 s ping on ``/api/tags``) or the model is not pulled,
``get_llm()`` raises :class:`LLMUnavailableError`. Only a working client is cached, so an
Ollama that starts, or a model that finishes downloading, is picked up without a restart.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.request
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Literal, NamedTuple, get_args

from govassist.core import config
from govassist.core.timing import record

if TYPE_CHECKING:
    from langchain_ollama import ChatOllama

logger = logging.getLogger(__name__)

PromptKind = Literal["grade", "grade_batch", "rewrite", "decompose", "extract_params", "answer", "judge"]
PROMPT_KINDS: tuple[PromptKind, ...] = get_args(PromptKind)


class PromptSpec(NamedTuple):
    """How the Ollama client asks for one prompt kind."""

    system: str  # the instructions; callers pass plain data as the human message
    # Most tokens the model may generate. Without a cap a small model can loop: llama3.2:3b
    # once generated ~29k tokens (13 minutes) for one call, and the request timeout never
    # fired because the stream kept producing tokens.
    max_tokens: int


PROMPTS: dict[PromptKind, PromptSpec] = {
    "grade": PromptSpec(
        max_tokens=5,
        system=(
            "You grade search results. Reply with exactly one word: 'yes' if the chunk helps "
            "answer the question, otherwise 'no'."
        ),
    ),
    "grade_batch": PromptSpec(
        max_tokens=64,  # a JSON list of one "yes"/"no" per chunk
        system=(
            "You grade search results for a question. For each numbered chunk decide whether it "
            'helps answer the question. Reply with a JSON list of "yes"/"no" strings, exactly '
            "one per chunk, in chunk order. JSON only."
        ),
    ),
    "rewrite": PromptSpec(
        max_tokens=64,
        system=(
            "Rewrite the search query so it retrieves better engineering / architecture / AI "
            "governance documents. Reply with the new query only."
        ),
    ),
    "decompose": PromptSpec(
        max_tokens=256,
        system=(
            "Split the user's question into 1 to 4 research sub-tasks for searching an engineering "
            "knowledge base of architecture decision records (ADRs), policies and runbooks.\n"
            "Rules:\n"
            "- Split only when the question asks for several distinct things, for example ADRs and "
            "policies and runbooks, or two separate topics.\n"
            "- A question about one thing stays one sub-task, worded as asked. Never split it into "
            "possible answers, options, regions or examples.\n"
            "- Every sub-task is a complete question that keeps the context of the original "
            "(the planned system, the data, the region, the model).\n"
            "Reply with a JSON list of strings only.\n"
            "Examples:\n"
            "Question: How long are database backups kept?\n"
            '["How long are database backups kept?"]\n'
            "Question: We are adding a message queue: which ADR covers queues, and which runbook "
            "applies when the queue is down?\n"
            '["Which ADR covers message queues for a service we are adding?", '
            '"Which runbook applies when the message queue is down?"]'
        ),
    ),
    "extract_params": PromptSpec(
        max_tokens=128,
        system=(
            "Extract compliance parameters from the question. Reply with a JSON object with "
            "keys data_type (public|internal|customer_pii), hosting_region "
            "(eu-west|eu-central|us-east|ap-south), model_type (self_hosted|third_party_api). "
            "Use null for any value the question does not determine. JSON only."
        ),
    ),
    "answer": PromptSpec(
        max_tokens=700,
        system=(
            "You are a governance assistant. Answer using only the provided context, cite "
            "sources by file name, and state explicitly which parts could not be answered."
        ),
    ),
    "judge": PromptSpec(
        max_tokens=5,
        system=(
            "You check whether an answer is faithful to its sources. Reply with exactly one word: "
            "'yes' if every factual claim in the answer is supported by the sources and every "
            "file it cites is among them (saying that something could not be answered is "
            "supported), otherwise 'no'."
        ),
    ),
}


class BaseLLM(ABC):
    """An LLM client: validates the prompt kind and records the call's duration."""

    model: str  # the model name, shown in the UI and in the evaluation reports

    def invoke(self, prompt_kind: PromptKind, prompt: str) -> str:
        """The model's answer to ``prompt``, a prompt of kind ``prompt_kind``."""
        if prompt_kind not in PROMPT_KINDS:
            raise ValueError(f"unknown prompt_kind {prompt_kind!r}; expected one of {PROMPT_KINDS}")
        start = time.perf_counter()
        try:
            return self._complete(prompt_kind, prompt)
        finally:
            record(f"llm.{prompt_kind}", time.perf_counter() - start)

    @abstractmethod
    def _complete(self, prompt_kind: PromptKind, prompt: str) -> str:
        """The provider-specific completion."""


# -------------------------------------------------------------------------- ollama
class OllamaLLM(BaseLLM):
    """Local model served by Ollama through ``langchain-ollama`` (no API key)."""

    def __init__(self, model: str, base_url: str, timeout: float) -> None:
        """One chat client per prompt kind, each with that kind's output cap."""
        self.model = model
        self.base_url = base_url
        self._chats = {
            kind: _build_chat_model(model, base_url, timeout, spec.max_tokens) for kind, spec in PROMPTS.items()
        }

    def _complete(self, prompt_kind: PromptKind, prompt: str) -> str:
        response = self._chats[prompt_kind].invoke([("system", PROMPTS[prompt_kind].system), ("human", prompt)])
        content = getattr(response, "content", response)
        return str(content).strip()


def _build_chat_model(model: str, base_url: str, timeout: float, max_tokens: int) -> ChatOllama:
    from langchain_ollama import ChatOllama  # imported lazily: importing this module needs no Ollama

    return ChatOllama(
        model=model,
        base_url=base_url,
        temperature=0,
        num_predict=max_tokens,
        client_kwargs={"timeout": timeout},
    )


def _fetch_tags(base_url: str, timeout: float) -> list[str]:
    """Names of the models Ollama has pulled. Raises on any connection problem."""
    with urllib.request.urlopen(f"{base_url}/api/tags", timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return [m.get("name", "") for m in payload.get("models", [])]


def _model_present(model: str, tags: list[str]) -> bool:
    if model in tags:
        return True
    if ":" not in model:
        return f"{model}:latest" in tags
    return False


# --------------------------------------------------------------------------- factory
class LLMUnavailableError(RuntimeError):
    """Ollama cannot serve the configured model: it is unreachable or the model is not pulled."""


_CacheKey = tuple[str, str]  # (model, base URL)
_CACHE: dict[_CacheKey, BaseLLM] = {}
_CACHE_LOCK = threading.Lock()


def reset_llm_cache() -> None:
    """Forget every cached client (tests that switch models call this)."""
    with _CACHE_LOCK:
        _CACHE.clear()


def get_llm() -> BaseLLM:
    """Return the Ollama client for the configured model and base URL (cached once connected).

    Raises :class:`LLMUnavailableError` when Ollama is not ready. A failure is not cached,
    so the next call probes Ollama again and picks up a server or model that is ready now.
    """
    key = (config.llm_model(), config.ollama_base_url())
    with _CACHE_LOCK:
        client = _CACHE.get(key)
        if client is None:
            client = _connect(*key)
            _CACHE[key] = client
        return client


def _connect(model: str, base_url: str) -> BaseLLM:
    """Check that Ollama serves ``model`` at ``base_url`` and build its client."""
    try:
        tags = _fetch_tags(base_url, config.OLLAMA_PING_TIMEOUT_SECONDS)
    except Exception as exc:  # any connection problem means Ollama is unavailable
        raise LLMUnavailableError(f"Ollama is unreachable at {base_url} ({exc}).") from exc
    if not _model_present(model, tags):
        available = ", ".join(tags) or "none"
        raise LLMUnavailableError(
            f"Ollama model {model!r} is not pulled (available: {available}). Run `ollama pull {model}`."
        )
    logger.info("Using local Ollama model %s at %s", model, base_url)
    return OllamaLLM(model, base_url, config.llm_request_timeout())
