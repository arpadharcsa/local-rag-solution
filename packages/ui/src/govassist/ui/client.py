"""HTTP client for the backend (:mod:`govassist.api.server`). The frontend imports no backend code.

``GOVASSIST_API_URL`` (environment or ``.env``) is the backend's base URL, default ``http://localhost:8000``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# A node can wait on one LLM completion (GOVASSIST_LLM_REQUEST_TIMEOUT, default 120 s) and retries:
# no read timeout between two stream lines, a short one to connect.
TIMEOUT = httpx.Timeout(10.0, read=None)


class ApiError(RuntimeError):
    """The backend could not be reached, answered with an error, or cut the stream short."""


class ApiStreamError(RuntimeError):
    """The workflow failed on the backend; ``failed_node`` is the node that was running."""

    def __init__(self, message: str, failed_node: str) -> None:
        """``message`` is the backend's ``<Type>: <text>``; ``failed_node`` the node that raised."""
        super().__init__(message)
        self.failed_node = failed_node


class UiSettings(BaseSettings):
    """The frontend's settings; each field ``x`` is read from ``GOVASSIST_X`` or ``.env``."""

    model_config = SettingsConfigDict(env_prefix="GOVASSIST_", env_file=".env", env_ignore_empty=True, extra="ignore")

    api_url: str = Field(default="http://localhost:8000", description="The backend's base URL.")

    @field_validator("api_url")
    @classmethod
    def _no_trailing_slash(cls, value: str) -> str:
        return value.strip().rstrip("/")


def api_url() -> str:
    """The backend's base URL (``GOVASSIST_API_URL``) without a trailing slash."""
    return UiSettings().api_url


def get_client() -> httpx.Client:
    """A new client for one exchange (tests replace this with FastAPI's TestClient)."""
    return httpx.Client(base_url=api_url(), timeout=TIMEOUT)


def llm_status() -> dict[str, Any] | None:
    """``{available, model[, error]}`` from ``GET /llm``, or ``None`` when the backend is unreachable.

    A 503 is an answer, not a failure: the backend is up and says why the LLM is unavailable.
    """
    try:
        with get_client() as client:
            response = client.get("/llm")
            if response.status_code != httpx.codes.SERVICE_UNAVAILABLE:
                response.raise_for_status()
            return response.json()
    except httpx.HTTPError:
        return None


def _decode(data: dict[str, Any]) -> dict[str, Any]:
    # ``results`` maps sub-task index -> result; JSON made the keys strings
    if isinstance(data.get("results"), dict):
        data["results"] = {int(k): v for k, v in data["results"].items()}
    return data


def stream(question: str) -> Iterator[dict[str, Any]]:
    """``{node: update}`` per node run, as ``workflow.stream()`` yields them in-process.

    Raises :class:`ApiStreamError` when the workflow failed on the backend and
    :class:`ApiError` when the backend could not be reached or the stream broke off.
    """
    try:
        with get_client() as client, client.stream("POST", "/ask/stream", json={"question": question}) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                line = line.strip()
                if not line:
                    continue
                event = json.loads(line)
                match event.get("type"):
                    case "update":
                        yield {event["node"]: _decode(event.get("data") or {})}
                    case "error":
                        raise ApiStreamError(event.get("message") or "unknown error", event.get("failed_node") or "")
                    case "end":
                        return
        raise ApiError("the API ended the stream before the run finished")
    except httpx.HTTPStatusError as exc:
        raise ApiError(f"the API answered HTTP {exc.response.status_code}: {exc.response.text[:200]}") from exc
    except httpx.HTTPError as exc:
        raise ApiError(f"cannot reach the API at {api_url()} ({type(exc).__name__}: {exc})") from exc
