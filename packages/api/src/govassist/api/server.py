"""HTTP API over the workflow: the backend the Streamlit frontend talks to.

    uvicorn govassist.api.server:app --host 0.0.0.0 --port 8000

Endpoints
---------
``GET  /health``      ``{"status": "ok", "index": true}``; 503 with ``"status": "no_index"`` until
                      ``python -m govassist.ingest`` has built the index.
``GET  /llm``         the LLM in use: ``{"mode": "ollama"|"dummy", "model", "provider"}``. ``mode``
                      is ``dummy`` both for ``LLM_PROVIDER=dummy`` and for the fallback when
                      Ollama is not ready (re-probed every ``OLLAMA_REPROBE_SECONDS``).
``POST /ask``         ``{"question"}`` -> the final workflow state (:func:`workflow.run`).
``POST /ask/stream``  ``{"question"}`` -> NDJSON, one JSON object per line:

    ``{"type": "update", "node": <name>, "data": {<state keys the node changed>}}``
        one per node run, exactly ``workflow.stream()``'s events (see the state contract in
        :mod:`govassist.api.workflow`). JSON object keys are strings, so the int sub-task
        indices of ``results`` and ``attempts`` arrive as ``"0"``, ``"1"``, ...
    ``{"type": "error", "message": "<Type>: <text>", "failed_node": <name>}``
        the workflow raised; ``failed_node`` is the node that was running. Last line.
    ``{"type": "end"}``
        the run finished. Last line.

The embedding model and the index are loaded once at start-up (``store.warm_up``), so the
first question does not pay the cold start.
"""
from __future__ import annotations

import json
import logging
import queue
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from typing import Any, cast

from fastapi import FastAPI
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from govassist.core import config, store

from . import llm, workflow
from .state import WorkflowState

logger = logging.getLogger(__name__)

# The node a run moves to after each node; check_completeness routes (see running_node).
NEXT_NODE = {
    "decompose": "extract_compliance_params",
    "extract_compliance_params": "research_subtask",
    "research_subtask": "check_completeness",
    "run_compliance_check": "collect_rule_evidence",
    "collect_rule_evidence": "synthesize_answer",
    "synthesize_answer": "verify_answer",
    "verify_answer": "verify_answer",
}


class AskRequest(BaseModel):
    question: str = Field(min_length=1)


# ------------------------------------------------------------------------- events
def merge_update(state: dict[str, Any], update: dict[str, Any]) -> None:
    """Fold one node's update into ``state`` as the graph's reducers do."""
    for key, value in update.items():
        if key == "steps":
            state.setdefault("steps", []).extend(value)
        elif key in ("results", "attempts"):  # parallel branches each add their own entry
            state[key] = {**(state.get(key) or {}), **value}
        else:
            state[key] = value


def running_node(last: str | None, state: dict[str, Any]) -> str:
    """The node that was running when the stream raised, given the last finished one."""
    if last is None:
        return "decompose"
    if last == "check_completeness":
        try:
            route = workflow.route_after_check(cast(WorkflowState, state))
        except Exception:  # noqa: BLE001 - best effort label only
            return "research_subtask"
        return route if isinstance(route, str) else "research_subtask"  # a list of Sends
    return NEXT_NODE.get(last, last)


def stream_events(question: str) -> Iterator[dict[str, Any]]:
    """The ``/ask/stream`` events for one question (see the module docstring)."""
    state: dict[str, Any] = {}
    last: str | None = None
    try:
        for event in workflow.stream(question):
            for node, update in event.items():
                merge_update(state, update or {})
                last = node
                yield {"type": "update", "node": node, "data": jsonable_encoder(update or {})}
    except Exception as exc:  # noqa: BLE001 - every failure becomes an error event
        logger.exception("workflow failed for question %r", question)
        yield {"type": "error", "message": f"{type(exc).__name__}: {exc}", "failed_node": running_node(last, state)}
        return
    yield {"type": "end"}


_DONE = object()


def _in_one_thread(produce: Callable[[], Iterator[Any]]) -> Iterator[Any]:
    """Run the generator ``produce()`` to the end in one worker thread; yield what it yields.

    Starlette advances a sync streaming body one item at a time on arbitrary pool threads,
    each in its own copy of the context. The workflow's timing accumulator is a context
    variable set and reset inside ``workflow.stream()``, so the whole run must stay in one
    thread and one context.
    """
    items: queue.Queue[Any] = queue.Queue()

    def worker() -> None:
        try:
            for item in produce():
                items.put(item)
        finally:
            items.put(_DONE)

    threading.Thread(target=worker, name="ask-stream", daemon=True).start()
    while (item := items.get()) is not _DONE:
        yield item


# ---------------------------------------------------------------------------- app
@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    try:
        logger.info("Warm-up done in %.2f s", store.warm_up())
    except Exception as exc:  # noqa: BLE001 - a failed warm-up only means a slower first query
        logger.warning("Warm-up failed (%s): the first question will load the model instead", exc)
    yield


app = FastAPI(title="GovAssist API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> JSONResponse:
    if store.index_exists():
        return JSONResponse({"status": "ok", "index": True})
    return JSONResponse({"status": "no_index", "index": False}, status_code=503)


@app.get("/llm")
def llm_status() -> dict[str, Any]:
    client = llm.get_llm()
    mode = getattr(client, "mode", "dummy")
    return {
        "mode": mode,
        "model": getattr(client, "model", None) or config.llm_model(),
        "provider": config.llm_provider(),
    }


@app.post("/ask")
def ask(request: AskRequest) -> Any:
    return jsonable_encoder(workflow.run(request.question))


@app.post("/ask/stream")
def ask_stream(request: AskRequest) -> StreamingResponse:
    lines = (json.dumps(event) + "\n" for event in _in_one_thread(lambda: stream_events(request.question)))
    return StreamingResponse(lines, media_type="application/x-ndjson")
