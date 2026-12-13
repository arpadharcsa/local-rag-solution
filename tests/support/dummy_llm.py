"""Deterministic test double for :class:`govassist.api.llm.BaseLLM` (no model, no network).

The root ``conftest.py`` serves it from ``get_llm()`` in every test. A structured call validates
the dummy's JSON answer against the caller's schema, as the Ollama client does. Its answers per
prompt kind:

* ``grade_batch``: ``yes`` for every chunk. Relevance comes from the retrieval
  distance gate instead: the tests set ``GOVASSIST_GRADE_MAX_DISTANCE`` to
  :data:`DUMMY_RELEVANCE_MAX_DISTANCE`, so a chunk is relevant when it is that close.
* ``rewrite``: the query plus the first governance keyword it lacks.
* ``decompose``: one sub-task per topic (ADRs, policies, runbooks) when the question names
  two or more, else the question itself.
* ``request_compliance_check``: a tool call with the data type, region and model type that keyword
  rules find, and ``incident`` when data was exposed, leaked or breached; ``null`` (no call) when
  one of the three is missing.
* ``answer``: echoes the lines that start with ``- `` / ``* `` (retrieved chunk bullets) and
  the lines that start with ``Compliance`` or ``Unanswered`` / ``Could not answer``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from langchain_core.tools import BaseTool

from govassist.api.llm import BaseLLM, Model
from govassist.api.prompts import PromptKind
from govassist.core import config

# Tuned on the sample KB with all-MiniLM-L6-v2: a chunk this close to the question is relevant.
DUMMY_RELEVANCE_MAX_DISTANCE = "0.60"

_REWRITE_KEYWORDS = ("policy", "architecture decision", "runbook", "governance")
_ANSWER_LINE_PREFIXES = ("- ", "* ", "Compliance", "Unanswered", "Could not answer")
_ANSWER_LINE_MAX_CHARS = 300
_TEXT_KINDS = ("rewrite", "answer")  # the other kinds answer in JSON, as structured calls do

_TOPICS = (
    # (regex on question, sub-task label)
    (re.compile(r"\badrs?\b|architecture decision", re.I), "architecture decision records (ADRs)"),
    (re.compile(r"polic(?:y|ies)", re.I), "security and governance policies"),
    (re.compile(r"runbooks?|playbooks?", re.I), "incident runbooks"),
)


class DummyLLM(BaseLLM):
    """Deterministic canned responses; needs no model and no network."""

    model = "dummy"

    def _complete(self, prompt_kind: PromptKind, prompt: str) -> str:
        handlers: dict[PromptKind, Callable[[str], object]] = {
            "grade_batch": self._grade_batch,
            "rewrite": self._rewrite,
            "decompose": self._decompose,
            "request_compliance_check": self._request_compliance_check,
            "answer": self._answer,
        }
        answer = handlers[prompt_kind](prompt)
        return str(answer) if prompt_kind in _TEXT_KINDS else json.dumps(answer)

    def _complete_structured(self, prompt_kind: PromptKind, prompt: str, schema: type[Model]) -> Model:
        return schema.model_validate_json(self._complete(prompt_kind, prompt))

    def _complete_tool_call(self, prompt_kind: PromptKind, prompt: str, tool: BaseTool) -> dict[str, Any] | None:
        arguments: dict[str, Any] | None = json.loads(self._complete(prompt_kind, prompt))
        return arguments

    @staticmethod
    def _grade_batch(prompt: str) -> list[str]:
        return ["yes"] * len(re.findall(r"^Chunk \d+", prompt, re.M))

    @staticmethod
    def _rewrite(prompt: str) -> str:
        query = prompt.strip()
        lowered = query.lower()
        for keyword in _REWRITE_KEYWORDS:
            if keyword not in lowered:
                return f"{query} {keyword}"
        return f"{query} guidelines"

    @staticmethod
    def _decompose(prompt: str) -> list[str]:
        question = prompt.strip()
        topics = [label for pattern, label in _TOPICS if pattern.search(question)]
        if len(topics) >= 2:
            # context = the part describing the plan, before the "which ..." ask
            head = re.split(r"[:?]|\bwhich\b|\bwhat\b", question, maxsplit=1, flags=re.I)[0].strip(" ,.")
            context = head or question
            subtasks = [f"Which {label} apply when: {context}?" for label in topics]
            return subtasks[: config.MAX_SUBTASKS]
        return [question]

    @staticmethod
    def _request_compliance_check(prompt: str) -> dict[str, str | None] | None:
        text = prompt.lower()

        data_type = None
        if re.search(r"customer[- ]data|customer pii|personal data|\bpii\b", text):
            data_type = "customer_pii"
        elif re.search(r"\binternal\b", text):
            data_type = "internal"
        elif re.search(r"\bpublic\b", text):
            data_type = "public"

        model = None
        if re.search(r"self[- ]hosted|on[- ]prem|local model|open[- ]source model", text):
            model = "self_hosted"
        elif re.search(r"third[- ]party|external (?:llm|model|api)|hosted api|\bopenai\b", text):
            model = "third_party_api"

        region = DummyLLM._hosting_region(text)
        if None in (data_type, region, model):
            return None
        incident = re.search(r"\b(?:exposed|leaked|breach(?:ed)?|compromised)\b", text)
        return {
            "data_type": data_type,
            "hosting_region": region,
            "model_type": model,
            "scenario": "incident" if incident else "planned_solution",
        }

    @staticmethod
    def _hosting_region(text: str) -> str | None:
        if re.search(r"non[- ]eu|outside (?:the )?eu|\bus[- ]east\b|united states|\bus region\b|\bin the us\b", text):
            return "us-east"
        if "ap-south" in text or re.search(r"\basia\b|\bindia\b", text):
            return "ap-south"
        if "eu-central" in text:
            return "eu-central"
        if "eu-west" in text or re.search(r"\beu\b", text):
            return "eu-west"
        return None

    @staticmethod
    def _answer(prompt: str) -> str:
        stripped = (line.strip() for line in prompt.splitlines())
        lines = [line[:_ANSWER_LINE_MAX_CHARS] for line in stripped if line.startswith(_ANSWER_LINE_PREFIXES)]
        if not lines:
            return "No relevant sources were found, so this question could not be answered."
        return "Based on the retrieved sources:\n" + "\n".join(lines)
