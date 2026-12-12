"""The LLM interface the graph nodes depend on, whatever serves the model."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Literal, TypeVar

from pydantic import BaseModel, RootModel

from govassist.core.timing import record

from ..prompts import PromptKind

Model = TypeVar("Model", bound=BaseModel)
T = TypeVar("T")


class LLMUnavailableError(RuntimeError):
    """Ollama cannot serve the configured model: it is unreachable or the model is not pulled."""


class Verdict(RootModel[Literal["yes", "no"]]):
    """A one-word yes/no answer (``grade``): the JSON string ``"yes"`` or ``"no"``."""

    @property
    def yes(self) -> bool:
        """True for ``yes``."""
        return self.root == "yes"


class BaseLLM(ABC):
    """An LLM client that records each call's duration under ``llm.<prompt_kind>``."""

    model: str  # the model name, shown in the UI and in the evaluation reports

    def invoke(self, prompt_kind: PromptKind, prompt: str) -> str:
        """The model's free-text answer to ``prompt``, a prompt of kind ``prompt_kind``."""
        return self._timed(prompt_kind, lambda: self._complete(prompt_kind, prompt))

    def invoke_structured(self, prompt_kind: PromptKind, prompt: str, schema: type[Model]) -> Model:
        """The model's answer to ``prompt`` as an instance of ``schema``; raises when it does not validate."""
        return self._timed(prompt_kind, lambda: self._complete_structured(prompt_kind, prompt, schema))

    @staticmethod
    def _timed(prompt_kind: PromptKind, call: Callable[[], T]) -> T:
        start = time.perf_counter()
        try:
            return call()
        finally:
            record(f"llm.{prompt_kind}", time.perf_counter() - start)

    @abstractmethod
    def _complete(self, prompt_kind: PromptKind, prompt: str) -> str:
        """The provider-specific free-text completion."""

    @abstractmethod
    def _complete_structured(self, prompt_kind: PromptKind, prompt: str, schema: type[Model]) -> Model:
        """The provider-specific completion constrained to ``schema``."""
