"""Single LLM abstraction used by every graph node.

``get_llm()`` returns an object with::

    llm.mode                      # "ollama" | "dummy"
    llm.invoke(prompt_kind, text) # -> str

``prompt_kind`` is one of ``grade, rewrite, decompose, extract_params, answer``.

Prompt conventions (callers pass plain data; the Ollama client adds the instructions):

* ``grade``          ``"Question: ...\\nChunk: ..."``  -> ``yes`` / ``no``
* ``rewrite``        the current search query         -> a better query
* ``decompose``      the user question                -> JSON list of 1-4 sub-task strings
* ``extract_params`` the user question                -> JSON object with ``data_type``,
                     ``hosting_region``, ``model_type`` (``null`` when not determinable)
* ``answer``         free text. The dummy answer echoes the lines that start with
                     ``- `` / ``* `` (retrieved chunk bullets) and the lines that start
                     with ``Compliance`` or ``Unanswered`` / ``Could not answer``.

Provider selection: ``LLM_PROVIDER=ollama|dummy``. When ollama is requested but
unreachable (2 s ping on ``/api/tags``) or the model is not pulled, a WARNING is logged
and the deterministic :class:`DummyLLM` is returned.
"""
from __future__ import annotations

import json
import logging
import re
import time
import urllib.request

from . import config
from .timing import record

logger = logging.getLogger(__name__)

PROMPT_KINDS = ("grade", "rewrite", "decompose", "extract_params", "answer")
MAX_SUBTASKS = 4

_SYSTEM_PROMPTS = {
    "grade": (
        "You grade search results. Reply with exactly one word: 'yes' if the chunk helps "
        "answer the question, otherwise 'no'."
    ),
    "rewrite": (
        "Rewrite the search query so it retrieves better engineering / architecture / AI "
        "governance documents. Reply with the new query only."
    ),
    "decompose": (
        "Split the question into 1 to 4 independent research sub-tasks. A simple question "
        "stays a single sub-task. Reply with a JSON list of strings only."
    ),
    "extract_params": (
        "Extract compliance parameters from the question. Reply with a JSON object with "
        "keys data_type (public|internal|customer_pii), hosting_region "
        "(eu-west|eu-central|us-east|ap-south), model_type (self_hosted|third_party_api). "
        "Use null for any value the question does not determine. JSON only."
    ),
    "answer": (
        "You are a governance assistant. Answer using only the provided context, cite "
        "sources by file name, and state explicitly which parts could not be answered."
    ),
}


class BaseLLM:
    mode = "base"

    def invoke(self, prompt_kind: str, prompt: str) -> str:
        if prompt_kind not in PROMPT_KINDS:
            raise ValueError(f"unknown prompt_kind {prompt_kind!r}; expected one of {PROMPT_KINDS}")
        start = time.perf_counter()
        try:
            return self._complete(prompt_kind, prompt)
        finally:
            record(f"llm.{prompt_kind}", time.perf_counter() - start)

    def _complete(self, prompt_kind: str, prompt: str) -> str:  # pragma: no cover
        raise NotImplementedError


# --------------------------------------------------------------------------- dummy
_REWRITE_KEYWORDS = ("policy", "architecture decision", "runbook", "governance")

_TOPICS = (
    # (regex on question, sub-task label)
    (re.compile(r"\badrs?\b|architecture decision", re.I), "architecture decision records (ADRs)"),
    (re.compile(r"polic(?:y|ies)", re.I), "security and governance policies"),
    (re.compile(r"runbooks?|playbooks?", re.I), "incident runbooks"),
)


class DummyLLM(BaseLLM):
    """Deterministic canned responses; needs no model and no network."""

    mode = "dummy"

    def _complete(self, prompt_kind: str, prompt: str) -> str:
        return getattr(self, f"_{prompt_kind}")(prompt)

    @staticmethod
    def _grade(prompt: str) -> str:
        return "yes"

    @staticmethod
    def _rewrite(prompt: str) -> str:
        query = prompt.strip()
        lowered = query.lower()
        for keyword in _REWRITE_KEYWORDS:
            if keyword not in lowered:
                return f"{query} {keyword}"
        return f"{query} guidelines"

    @staticmethod
    def _decompose(prompt: str) -> str:
        question = prompt.strip()
        topics = [label for pattern, label in _TOPICS if pattern.search(question)]
        if len(topics) >= 2:
            # context = the part describing the plan, before the "which ..." ask
            head = re.split(r"[:?]|\bwhich\b|\bwhat\b", question, maxsplit=1, flags=re.I)[0].strip(" ,.")
            context = head or question
            subtasks = [f"Which {label} apply when: {context}?" for label in topics]
            return json.dumps(subtasks[:MAX_SUBTASKS])
        return json.dumps([question])

    @staticmethod
    def _extract_params(prompt: str) -> str:
        text = prompt.lower()

        data_type = None
        if re.search(r"customer[- ]data|customer pii|personal data|\bpii\b", text):
            data_type = "customer_pii"
        elif re.search(r"\binternal\b", text):
            data_type = "internal"
        elif re.search(r"\bpublic\b", text):
            data_type = "public"

        region = None
        if re.search(r"non[- ]eu|outside (?:the )?eu|\bus[- ]east\b|united states|\bus region\b|\bin the us\b", text):
            region = "us-east"
        elif "ap-south" in text or re.search(r"\basia\b|\bindia\b", text):
            region = "ap-south"
        elif "eu-central" in text:
            region = "eu-central"
        elif "eu-west" in text or re.search(r"\beu\b", text):
            region = "eu-west"

        model = None
        if re.search(r"self[- ]hosted|on[- ]prem|local model|open[- ]source model", text):
            model = "self_hosted"
        elif re.search(r"third[- ]party|external (?:llm|model|api)|hosted api|\bopenai\b", text):
            model = "third_party_api"

        return json.dumps({"data_type": data_type, "hosting_region": region, "model_type": model})

    @staticmethod
    def _answer(prompt: str) -> str:
        keep = ("- ", "* ", "Compliance", "Unanswered", "Could not answer")
        lines = [ln.strip()[:300] for ln in prompt.splitlines() if ln.strip().startswith(keep)]
        if not lines:
            return "No relevant sources were found, so this question could not be answered."
        return "Based on the retrieved sources:\n" + "\n".join(lines)


# -------------------------------------------------------------------------- ollama
class OllamaLLM(BaseLLM):
    """Local model served by Ollama through ``langchain-ollama`` (no API key)."""

    mode = "ollama"

    def __init__(self, model: str, base_url: str, timeout: float) -> None:
        self.model = model
        self.base_url = base_url
        self._chat = _build_chat_model(model, base_url, timeout)

    def _complete(self, prompt_kind: str, prompt: str) -> str:
        response = self._chat.invoke(
            [("system", _SYSTEM_PROMPTS[prompt_kind]), ("human", prompt)]
        )
        content = getattr(response, "content", response)
        return str(content).strip()


def _build_chat_model(model: str, base_url: str, timeout: float):
    from langchain_ollama import ChatOllama  # imported lazily: dummy mode needs no Ollama

    return ChatOllama(
        model=model,
        base_url=base_url,
        temperature=0,
        client_kwargs={"timeout": timeout},
    )


def _fetch_tags(base_url: str, timeout: float) -> list[str]:
    """Names of the models Ollama has pulled. Raises on any connection problem."""
    with urllib.request.urlopen(f"{base_url}/api/tags", timeout=timeout) as resp:  # noqa: S310
        payload = json.loads(resp.read().decode("utf-8"))
    return [m.get("name", "") for m in payload.get("models", [])]


def _model_present(model: str, tags: list[str]) -> bool:
    if model in tags:
        return True
    if ":" not in model:
        return f"{model}:latest" in tags
    return False


# --------------------------------------------------------------------------- factory
_CACHE: dict[tuple[str, str, str], BaseLLM] = {}


def reset_llm_cache() -> None:
    _CACHE.clear()


def get_llm() -> BaseLLM:
    """Return the configured LLM client (cached per provider/model/base URL)."""
    provider = config.llm_provider()
    model = config.llm_model()
    base_url = config.ollama_base_url()
    key = (provider, model, base_url)
    if key not in _CACHE:
        _CACHE[key] = _create_llm(provider, model, base_url)
    return _CACHE[key]


def _create_llm(provider: str, model: str, base_url: str) -> BaseLLM:
    if provider == "dummy":
        logger.warning("LLM_PROVIDER=dummy: dummy fallback LLM is active (deterministic canned responses).")
        return DummyLLM()
    if provider != "ollama":
        logger.warning("Unknown LLM_PROVIDER %r: dummy fallback LLM is active.", provider)
        return DummyLLM()
    try:
        tags = _fetch_tags(base_url, config.OLLAMA_PING_TIMEOUT_SECONDS)
    except Exception as exc:  # noqa: BLE001 - any failure means fall back
        logger.warning(
            "Ollama is unreachable at %s (%s): dummy fallback LLM is active.", base_url, exc
        )
        return DummyLLM()
    if not _model_present(model, tags):
        logger.warning(
            "Ollama model %r is not pulled (available: %s): dummy fallback LLM is active. "
            "Run `ollama pull %s`.",
            model,
            ", ".join(tags) or "none",
            model,
        )
        return DummyLLM()
    logger.info("Using local Ollama model %s at %s", model, base_url)
    return OllamaLLM(model, base_url, config.llm_request_timeout())
