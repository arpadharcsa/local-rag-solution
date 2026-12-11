"""HTTP API over the workflow: the backend the Streamlit frontend talks to.

    uvicorn govassist.api.server:app --host 0.0.0.0 --port 8000

Endpoints
---------
``GET  /health``      ``{"status": "ok", "index": true}``; 503 with ``"status": "no_index"`` until
                      ``python -m govassist.ingest`` has built the index.
``GET  /llm``         the LLM in use: ``{"available": true, "model"}``; 503 with
                      ``{"available": false, "model", "error"}`` while Ollama is unreachable or
                      the model is not pulled (probed again on every call until it is ready).
``POST /ask``         ``{"question"}`` -> the final workflow state (:func:`workflow.run`).
``POST /ask/stream``  ``{"question"}`` -> NDJSON, one JSON object per line:

    ``{"type": "update", "node": <name>, "data": {<state keys the node changed>}}``
        one per node run, exactly ``workflow.stream()``'s events (see the state contract in
        :mod:`govassist.api.workflow`). JSON object keys are strings, so the int sub-task
        indices of ``results`` and ``attempts`` arrive as ``"0"``, ``"1"``, ...
    ``{"type": "error", "message": "<Type>: <text>", "failed_node": <name>}``
        the workflow raised; ``failed_node`` is the node that raised (``workflow`` when the
        failure happened outside any node). Last line.
    ``{"type": "end"}``
        the run finished. Last line.

At start-up the settings in effect are logged, and the embedding model and the index are
loaded once (``store.warm_up``), so the first question does not pay the cold start.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from govassist.core import config, store

from . import llm, workflow

logger = logging.getLogger(__name__)

OUTSIDE_ANY_NODE = "workflow"  # failed_node of a failure the workflow raised between nodes


class AskRequest(BaseModel):
    """The body of ``POST /ask`` and ``POST /ask/stream``."""

    question: str = Field(min_length=1)


# ------------------------------------------------------------------------- events
def stream_events(question: str) -> Iterator[dict[str, Any]]:
    """The ``/ask/stream`` events for one question (see the module docstring)."""
    try:
        for event in workflow.stream(question):
            for node, update in event.items():
                yield {"type": "update", "node": node, "data": jsonable_encoder(update or {})}
    except Exception as exc:  # every failure becomes an error event
        logger.exception("workflow failed for question %r", question)
        yield _error_event(exc)
        return
    yield {"type": "end"}


def _error_event(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, workflow.NodeFailedError):
        return {"type": "error", "message": str(exc), "failed_node": exc.node}
    return {"type": "error", "message": f"{type(exc).__name__}: {exc}", "failed_node": OUTSIDE_ANY_NODE}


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
    """Log the settings in effect, then warm up the embedding model and the index before the first request.

    Invalid settings raise :class:`config.ConfigError` here, so the API does not start with them.
    """
    logger.info("Settings: %s", config.get_settings().model_dump_json())
    try:
        logger.info("Warm-up done in %.2f s", store.warm_up())
    except Exception as exc:  # noqa: BLE001 - a failed warm-up only means a slower first query
        logger.warning("Warm-up failed (%s): the first question will load the model instead", exc)
    yield


app = FastAPI(title="GovAssist API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> JSONResponse:
    """200 when the index is built, 503 until then."""
    if store.index_exists():
        return JSONResponse({"status": "ok", "index": True})
    return JSONResponse({"status": "no_index", "index": False}, status_code=503)


@app.get("/llm")
def llm_status() -> JSONResponse:
    """The LLM in use, or 503 with the reason it is unavailable (see the module docstring)."""
    model = config.get_settings().llm_model
    try:
        llm.get_llm()
    except llm.LLMUnavailableError as exc:
        return JSONResponse({"available": False, "model": model, "error": str(exc)}, status_code=503)
    return JSONResponse({"available": True, "model": model})


@app.post("/ask")
def ask(request: AskRequest) -> dict[str, Any]:
    """Run the workflow and return its final state."""
    return jsonable_encoder(workflow.run(request.question))


@app.post("/ask/stream")
def ask_stream(request: AskRequest) -> StreamingResponse:
    """Run the workflow and stream its updates as NDJSON (see the module docstring)."""
    lines = (json.dumps(event) + "\n" for event in _in_one_thread(lambda: stream_events(request.question)))
    return StreamingResponse(lines, media_type="application/x-ndjson")
