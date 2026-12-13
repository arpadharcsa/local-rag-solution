"""The single LLM abstraction every graph node uses: a local model served by Ollama (no API key).

``get_llm()`` returns a :class:`BaseLLM`::

    llm.model                                     # the Ollama model name
    llm.invoke(prompt_kind, text)                 # -> str, for the free-text kinds
    llm.invoke_structured(prompt_kind, text, M)   # -> an instance of the pydantic model M
    llm.invoke_tool(prompt_kind, text, tool)      # -> the arguments of the model's call of tool, or None

``prompt_kind`` names a system prompt in :mod:`govassist.api.prompts`.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Any, TypeVar, cast

from langchain_core.tools import BaseTool
from langchain_ollama import ChatOllama
from ollama import Client
from pydantic import BaseModel

from govassist.core import config
from govassist.core.timing import measure

from .prompts import PROMPTS, PromptKind

logger = logging.getLogger(__name__)

Model = TypeVar("Model", bound=BaseModel)


class LLMUnavailableError(RuntimeError):
    """Ollama cannot serve the configured model: it is unreachable or the model is not pulled."""


class BaseLLM(ABC):
    """An LLM client that records each call's duration under ``llm.<prompt_kind>``."""

    model: str  # the model name, shown in the UI and in the evaluation reports

    def invoke(self, prompt_kind: PromptKind, prompt: str) -> str:
        """The model's free-text answer to ``prompt``, a prompt of kind ``prompt_kind``."""
        with measure(f"llm.{prompt_kind}"):
            return self._complete(prompt_kind, prompt)

    def invoke_structured(self, prompt_kind: PromptKind, prompt: str, schema: type[Model]) -> Model:
        """The model's answer to ``prompt`` as an instance of ``schema``; raises when it does not validate."""
        with measure(f"llm.{prompt_kind}"):
            return self._complete_structured(prompt_kind, prompt, schema)

    def invoke_tool(self, prompt_kind: PromptKind, prompt: str, tool: BaseTool) -> dict[str, Any] | None:
        """Offer ``tool`` to the model: the arguments it calls it with, or None when it does not call it.

        The tool is not run, and the arguments are the model's own: the caller validates them.
        """
        with measure(f"llm.{prompt_kind}"):
            return self._complete_tool_call(prompt_kind, prompt, tool)

    @abstractmethod
    def _complete(self, prompt_kind: PromptKind, prompt: str) -> str:
        """The provider-specific free-text completion."""

    @abstractmethod
    def _complete_structured(self, prompt_kind: PromptKind, prompt: str, schema: type[Model]) -> Model:
        """The provider-specific completion constrained to ``schema``."""

    @abstractmethod
    def _complete_tool_call(self, prompt_kind: PromptKind, prompt: str, tool: BaseTool) -> dict[str, Any] | None:
        """The provider-specific completion with ``tool`` bound to the model."""


class OllamaLLM(BaseLLM):
    """A model served by Ollama.

    A structured call hands the schema's JSON schema to Ollama, which constrains the output to
    it; an answer that still does not validate raises. Each schema is the format its prompt
    already asks for (a JSON list), so the model answers as it would without the
    constraint: a wrapping JSON object made llama3.2:3b grade a fifth fewer chunks relevant.

    A tool call is not constrained that way, and Ollama cannot force one (it ignores ``tool_choice``).
    """

    def __init__(self, model: str, base_url: str, timeout: float) -> None:
        """One chat client per prompt kind, each with that kind's output cap."""
        self.model = model
        self._chats = {
            kind: _build_chat_model(model, base_url, timeout, spec.max_tokens) for kind, spec in PROMPTS.items()
        }

    def _complete(self, prompt_kind: PromptKind, prompt: str) -> str:
        return str(self._chats[prompt_kind].invoke(_messages(prompt_kind, prompt)).content).strip()

    def _complete_structured(self, prompt_kind: PromptKind, prompt: str, schema: type[Model]) -> Model:
        structured = self._chats[prompt_kind].with_structured_output(schema, method="json_schema")
        return cast("Model", structured.invoke(_messages(prompt_kind, prompt)))

    def _complete_tool_call(self, prompt_kind: PromptKind, prompt: str, tool: BaseTool) -> dict[str, Any] | None:
        answer = self._chats[prompt_kind].bind_tools([tool]).invoke(_messages(prompt_kind, prompt))
        return next((call["args"] for call in answer.tool_calls if call["name"] == tool.name), None)


def _messages(prompt_kind: PromptKind, prompt: str) -> list[tuple[str, str]]:
    return [("system", PROMPTS[prompt_kind].system), ("human", prompt)]


def _build_chat_model(model: str, base_url: str, timeout: float, max_tokens: int) -> ChatOllama:
    """``reasoning=False``: a thinking model would spend the output cap on its thoughts and answer nothing."""
    return ChatOllama(
        model=model,
        base_url=base_url,
        temperature=0,
        reasoning=False,
        num_predict=max_tokens,
        client_kwargs={"timeout": timeout},
    )


# ----------------------------------------------------------------------- connecting
def get_llm() -> BaseLLM:
    """The client for the configured model; raises :class:`LLMUnavailableError` when Ollama is not ready."""
    settings = config.get_settings()
    return connect(settings.llm_model, settings.ollama_base_url)


@lru_cache
def connect(model: str, base_url: str) -> BaseLLM:
    """Check that Ollama serves ``model`` at ``base_url`` and build its client.

    Raises :class:`LLMUnavailableError` when Ollama is unreachable or the model is not pulled.
    ``lru_cache`` keeps a working client but not a failure, so the next call probes Ollama again
    and picks up a server that started, or a model that finished downloading, without a restart.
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
    return [model.model or "" for model in Client(host=base_url, timeout=timeout).list().models]


def _model_present(model: str, tags: list[str]) -> bool:
    if model in tags:
        return True
    if ":" not in model:
        return f"{model}:latest" in tags
    return False
