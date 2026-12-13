"""Reading the LLM's ``decompose`` answer and the arguments of its compliance tool call.

A compliance parameter also counts only when the question itself states it: llama3.2:3b
filled in all three (public, eu-west, third_party_api) for "How do I configure a
Kubernetes horizontal pod autoscaler?", and the tool then judged a plan nobody described.
For the same reason an ``incident`` scenario counts only when the question uses incident
wording; any other question is checked as a planned solution.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import RootModel

from govassist.core import config

from ..tools.compliance.check import DEFAULT_SCENARIO, Workload


class Subtasks(RootModel[list[str]]):
    """The ``decompose`` answer: a JSON list of sub-task strings."""


# parameter -> wording that shows the question talks about it
_PARAM_CUES = {
    "data_type": re.compile(r"\bdata\b|\bpii\b|personal|customer", re.I),
    "hosting_region": re.compile(
        # "US" the country only in capitals or after "the": "us" is usually the pronoun
        r"\bregions?\b|\beu\b|non[- ]eu|(?-i:\bUS\b)|\bthe us\b|\b(?:us|eu|ap)[- ](?:east|west|central|south)\b|europe|"
        r"\basia\b|\bindia\b|united states|america|\bhost(?:s|ed|ing)? (?:it )?in\b",
        re.I,
    ),
    "model_type": re.compile(r"\bmodels?\b|\bllms?\b|\bapis?\b|self[- ]hosted|third[- ]party|openai|on[- ]prem", re.I),
}
# wording that shows the question may describe something that already happened
_INCIDENT_CUE = re.compile(r"\bincidents?\b|\bbreach|\bexpos(?:ed|ure)\b|\bleak|\bcompromised\b", re.I)


def clean_subtasks(answer: Subtasks) -> list[str] | None:
    """The non-empty sub-tasks of a ``decompose`` answer (at most ``MAX_SUBTASKS``), or None."""
    subtasks = [item.strip() for item in answer.root if item.strip()]
    return subtasks[: config.MAX_SUBTASKS] or None


def checked_arguments(arguments: dict[str, Any], question: str) -> dict[str, str]:
    """The arguments of the model's compliance tool call, validated against the tool's schema.

    ``scenario`` stays ``incident`` only when ``question`` has incident wording, else it is
    ``planned_solution``. Raises ``pydantic.ValidationError`` for a missing or unsupported argument.
    """
    checked: dict[str, str] = Workload.model_validate(arguments).model_dump()
    if not _INCIDENT_CUE.search(question):
        checked["scenario"] = DEFAULT_SCENARIO
    return checked


def unstated_params(question: str) -> list[str]:
    """The compliance parameters the question does not mention at all."""
    return [name for name, cue in _PARAM_CUES.items() if not cue.search(question)]
