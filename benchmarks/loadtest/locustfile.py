"""Locust load test of ``POST /ask``: 100 evaluation questions, then the HTML and CSV reports.

Needs a running API (see the README), then::

    uv run locust            # settings: [tool.locust] in pyproject.toml
    uv run locust -u 4       # 4 concurrent users

The report's ``LLM`` and ``search`` rows are the calls inside the ``/ask`` requests, from the
timings the API returns; the one with the most total time is the bottleneck.
"""

from __future__ import annotations

import random
from http import HTTPStatus
from pathlib import Path
from typing import Any

import gevent
import yaml
from locust import HttpUser, task
from locust.exception import StopUser

QUESTIONS_PATH = Path(__file__).resolve().parents[1] / "eval" / "questions.yaml"
QUERIES = 100
SEED = 42  # the same questions in the same order on every run
REQUEST_TIMEOUT_S = 300


def sample_questions() -> list[str]:
    """``QUERIES`` evaluation questions, drawn with replacement."""
    questions = [item["question"] for item in yaml.safe_load(QUESTIONS_PATH.read_text(encoding="utf-8"))]
    return random.Random(SEED).choices(questions, k=QUERIES)


class AskUser(HttpUser):
    """A user who asks one question after the other, without a pause."""

    questions = iter(sample_questions())  # shared: the users work through one list

    @task
    def ask(self) -> None:
        """Ask the next question, or end the run when there is none left."""
        question = next(self.questions, None)
        if question is None:
            # Not called directly: quit() stops every user, this one included, and would be cut short.
            # "Later" is after this user is gone, else Locust logs an error about it.
            gevent.spawn_later(0, self.environment.runner.quit)
            raise StopUser
        response = self.client.post("/ask", json={"question": question}, timeout=REQUEST_TIMEOUT_S)
        if response.status_code == HTTPStatus.OK:  # 0 when the connection failed
            self._log_calls(response.json())

    def _log_calls(self, state: dict[str, Any]) -> None:
        """Add the LLM calls and searches of one answer to the report, each at its kind's mean duration.

        They go to their own rows only. Firing Locust's ``request`` event would count them as
        requests too, in the "Aggregated" row and the charts.
        """
        for stage, calls in state["call_counts"].items():
            if stage.startswith("llm."):
                entry = self.environment.stats.get(stage.removeprefix("llm."), "LLM")
            elif stage == "retrieval":
                entry = self.environment.stats.get(stage, "search")
            else:
                continue  # a workflow node: its time already contains the calls it made
            mean_ms = state["timings"][stage] / calls * 1000
            for _ in range(calls):
                entry.log(mean_ms, 0)
