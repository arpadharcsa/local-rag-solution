"""What turns a plain function of the state into a workflow node: its name, timing and steps."""

from __future__ import annotations

import functools
import time
from collections.abc import Callable
from typing import Any, ParamSpec, TypedDict

from langgraph.errors import GraphBubbleUp

from govassist.core.timing import record

from ..state import StepRecord, StepStatus

P = ParamSpec("P")  # a node takes the state, or its Send payload
NodeFn = Callable[P, dict[str, Any]]


class NodeFailedError(RuntimeError):
    """A workflow node raised: ``node`` is its name, ``cause`` what it raised."""

    def __init__(self, node: str, cause: Exception) -> None:
        """Wrap ``cause``; the message is ``"<cause type>: <cause>"``."""
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.node = node
        self.cause = cause


class Step(TypedDict):
    """What a node reports of one step; :func:`workflow_node` completes it to a ``StepRecord``."""

    detail: str
    status: StepStatus


def step(detail: str, status: StepStatus = "done") -> Step:
    """One step of the running node."""
    return Step(detail=detail, status=status)


def workflow_node(name: str) -> Callable[[NodeFn[P]], NodeFn[P]]:
    """Make the decorated function the workflow node ``name``.

    The wrapper times the node, gives its steps their ``name`` and ``duration``, and
    re-raises a failure as :class:`NodeFailedError` so callers know which node failed.
    """

    def decorator(fn: NodeFn[P]) -> NodeFn[P]:
        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> dict[str, Any]:
            start = time.perf_counter()
            try:
                update = fn(*args, **kwargs)
            except GraphBubbleUp:  # LangGraph's own control flow, not a failure
                raise
            except Exception as exc:
                raise NodeFailedError(name, exc) from exc
            finally:
                duration = time.perf_counter() - start
                record(name, duration)
            update["steps"] = [
                StepRecord(name=name, detail=made["detail"], status=made["status"], duration=round(duration, 4))
                for made in update.get("steps", [])
            ]
            return update

        return wrapper

    return decorator
