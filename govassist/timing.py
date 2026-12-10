"""Per-run timing accumulator and the ``timed`` decorator.

Stages are free-form strings. Conventions used across the code base:

* ``retrieval``          one RAG ``retrieve`` call
* ``llm.<prompt_kind>``  one LLM call (``llm.grade``, ``llm.decompose`` ...)
* ``<node name>``        a main-workflow node wrapped with ``timed``

A run installs its own :class:`TimingAccumulator` with :func:`use_accumulator`; code
that records while none is installed writes to a process-wide default one. The
accumulator is stored in a ``ContextVar`` so concurrent runs do not mix up.
"""
from __future__ import annotations

import contextlib
import contextvars
import functools
import threading
import time
from collections.abc import Callable, Iterator


class TimingAccumulator:
    """Thread-safe ``stage -> list of durations (seconds)``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._durations: dict[str, list[float]] = {}

    def add(self, stage: str, seconds: float) -> None:
        with self._lock:
            self._durations.setdefault(stage, []).append(float(seconds))

    def totals(self) -> dict[str, float]:
        """Total seconds per stage."""
        with self._lock:
            return {k: sum(v) for k, v in self._durations.items()}

    def calls(self) -> dict[str, list[float]]:
        """Every recorded duration per stage (copy)."""
        with self._lock:
            return {k: list(v) for k, v in self._durations.items()}

    def reset(self) -> None:
        with self._lock:
            self._durations.clear()


_DEFAULT = TimingAccumulator()
_CURRENT: contextvars.ContextVar[TimingAccumulator | None] = contextvars.ContextVar(
    "govassist_timing", default=None
)


def current_accumulator() -> TimingAccumulator:
    return _CURRENT.get() or _DEFAULT


@contextlib.contextmanager
def use_accumulator(acc: TimingAccumulator | None = None) -> Iterator[TimingAccumulator]:
    """Install ``acc`` (a fresh one by default) for the current context."""
    acc = acc or TimingAccumulator()
    token = _CURRENT.set(acc)
    try:
        yield acc
    finally:
        _CURRENT.reset(token)


def record(stage: str, seconds: float) -> None:
    current_accumulator().add(stage, seconds)


def timed(stage: str) -> Callable:
    """Decorator: record the wall-clock duration of each call under ``stage``.

    The duration is recorded even when the wrapped function raises.
    """

    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                record(stage, time.perf_counter() - start)

        return wrapper

    return decorator
