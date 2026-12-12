"""The Ollama client: a local model reached through ``langchain-ollama`` (no API key).

A structured call hands the schema's JSON schema to Ollama, which constrains the output to it
(no JSON fishing in free text); an answer that still does not validate raises. Each schema is
the format its prompt already asks for (a JSON list, a JSON object, one word), so the model
answers as it would without the constraint: a wrapping JSON object made llama3.2:3b grade a
fifth fewer chunks relevant.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, cast

from govassist.core import config

from ..prompts import PROMPTS, PromptKind
from .base import BaseLLM, LLMUnavailableError, Model

if TYPE_CHECKING:
    from langchain_ollama import ChatOllama

logger = logging.getLogger(__name__)


class OllamaLLM(BaseLLM):
    """A model served by Ollama."""

    def __init__(self, model: str, base_url: str, timeout: float) -> None:
        """One chat client per prompt kind, each with that kind's output cap."""
        self.model = model
        self.base_url = base_url
        self._chats = {
            kind: _build_chat_model(model, base_url, timeout, spec.max_tokens) for kind, spec in PROMPTS.items()
        }

    def _complete(self, prompt_kind: PromptKind, prompt: str) -> str:
        response = self._chats[prompt_kind].invoke(_messages(prompt_kind, prompt))
        content = getattr(response, "content", response)
        return str(content).strip()

    def _complete_structured(self, prompt_kind: PromptKind, prompt: str, schema: type[Model]) -> Model:
        structured = self._chats[prompt_kind].with_structured_output(schema, method="json_schema")
        return cast("Model", structured.invoke(_messages(prompt_kind, prompt)))


def _messages(prompt_kind: PromptKind, prompt: str) -> list[tuple[str, str]]:
    return [("system", PROMPTS[prompt_kind].system), ("human", prompt)]


def _build_chat_model(model: str, base_url: str, timeout: float, max_tokens: int) -> ChatOllama:
    from langchain_ollama import ChatOllama  # imported lazily: importing this module needs no Ollama

    return ChatOllama(
        model=model,
        base_url=base_url,
        temperature=0,
        num_predict=max_tokens,
        client_kwargs={"timeout": timeout},
    )


# ----------------------------------------------------------------------- connecting
def connect(model: str, base_url: str) -> BaseLLM:
    """Check that Ollama serves ``model`` at ``base_url`` and build its client.

    Raises :class:`LLMUnavailableError` when Ollama is unreachable or the model is not pulled.
    """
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
    return OllamaLLM(model, base_url, config.get_settings().llm_request_timeout)


def _fetch_tags(base_url: str, timeout: float) -> list[str]:
    """Names of the models Ollama has pulled. Raises on any connection problem."""
    from ollama import Client  # installed with langchain-ollama

    return [model.model or "" for model in Client(host=base_url, timeout=timeout).list().models]


def _model_present(model: str, tags: list[str]) -> bool:
    if model in tags:
        return True
    if ":" not in model:
        return f"{model}:latest" in tags
    return False
