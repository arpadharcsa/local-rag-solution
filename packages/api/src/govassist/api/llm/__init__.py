"""The single LLM abstraction every graph node uses: a local model served by Ollama.

``get_llm()`` returns a :class:`BaseLLM`::

    llm.model                                     # the Ollama model name
    llm.invoke(prompt_kind, text)                 # -> str, for the free-text kinds
    llm.invoke_structured(prompt_kind, text, M)   # -> an instance of the pydantic model M

``prompt_kind`` names a system prompt in :mod:`govassist.api.prompts`.

Modules: :mod:`.base` (the interface), :mod:`.ollama` (the Ollama client), :mod:`.factory`
(``get_llm`` and its cache).
"""

from .base import BaseLLM, LLMUnavailableError, Model, Verdict
from .factory import get_llm, reset_llm_cache

__all__ = ["BaseLLM", "LLMUnavailableError", "Model", "Verdict", "get_llm", "reset_llm_cache"]
