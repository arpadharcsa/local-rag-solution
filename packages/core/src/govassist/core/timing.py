"""Per-run timing accumulator and the ``measure`` block.

Stages are free-form strings. Conventions used across the code base:

* ``retrieval``          one ``search_knowledge_base`` call (in a ``measure`` block)
* ``llm.<prompt_kind>``  one LLM call (``llm.grade_batch``, ``llm.decompose`` ...)
* ``<node name>``        one run of a main-workflow node (recorded by ``workflow_node``)
* ``ingest.<stage>``     one ingestion stage (``govassist.ingest.pipeline``)

A run installs its own :class:`TimingAccumulator` with :func:`use_accumulator`; code
that records while none is installed writes to a process-wide default one. The
accumulator is stored in a ``ContextVar`` so concurrent runs do not mix up.
"""

from __future__ import annotations

import contextlib
import contextvars
import threading
import time
from collections.abc import Iterator


class TimingAccumulator:
    """Thread-safe ``stage -> list of durations (seconds)``."""

    def __init__(self) -> None:
        """An empty accumulator."""
        self._lock = threading.Lock()
        self._durations: dict[str, list[float]] = {}

    def add(self, stage: str, seconds: float) -> None:
        """Record one call of ``stage`` that took ``seconds``."""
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
        """Forget every recorded duration."""
        with self._lock:
            self._durations.clear()


_DEFAULT = TimingAccumulator()
_CURRENT: contextvars.ContextVar[TimingAccumulator | None] = contextvars.ContextVar("govassist_timing", default=None)


def current_accumulator() -> TimingAccumulator:
    """The accumulator of the current run, or the process-wide default one."""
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
    """Record one call of ``stage`` in the current run's accumulator."""
    current_accumulator().add(stage, seconds)


@contextlib.contextmanager
def measure(stage: str) -> Iterator[None]:
    """Record the wall-clock duration of the block under ``stage``, also when it raises."""
    start = time.perf_counter()
    try:
        yield
    finally:
        record(stage, time.perf_counter() - start)
