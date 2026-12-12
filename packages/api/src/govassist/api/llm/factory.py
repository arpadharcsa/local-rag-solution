"""``get_llm()``: the client for the configured model, cached once it is connected."""

from __future__ import annotations

import threading

from govassist.core import config

from .base import BaseLLM
from .ollama import connect

_CacheKey = tuple[str, str]  # (model, base URL)
_CACHE: dict[_CacheKey, BaseLLM] = {}
_CACHE_LOCK = threading.Lock()


def get_llm() -> BaseLLM:
    """Return the Ollama client for the configured model and base URL (cached once connected).

    Raises :class:`~govassist.api.llm.LLMUnavailableError` when Ollama is not ready. A failure is
    not cached, so the next call probes Ollama again and picks up a server that started, or a
    model that finished downloading, without a restart.
    """
    settings = config.get_settings()
    key = (settings.llm_model, settings.ollama_base_url)
    with _CACHE_LOCK:
        client = _CACHE.get(key)
        if client is None:
            client = connect(*key)
            _CACHE[key] = client
        return client


def reset_llm_cache() -> None:
    """Forget every cached client (tests that switch models call this)."""
    with _CACHE_LOCK:
        _CACHE.clear()
