"""Reading the ``decompose`` and ``extract_params`` answers of the LLM.

A compliance parameter also counts only when the question itself states it: llama3.2:3b
filled in all three (public, eu-west, third_party_api) for "How do I configure a
Kubernetes horizontal pod autoscaler?", and the tool then judged a plan nobody described.
For the same reason an ``incident`` scenario counts only when the question uses incident
wording; any other question is checked as a planned solution.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, RootModel

from govassist.core import config

from ..compliance.rules import DataType, HostingRegion, ModelType, Scenario
from ..compliance.tool import DEFAULT_SCENARIO


class Subtasks(RootModel[list[str]]):
    """The ``decompose`` answer: a JSON list of sub-task strings."""


class ComplianceParams(BaseModel):
    """The ``extract_params`` answer; ``None`` for a value the question does not determine."""

    data_type: DataType | None
    hosting_region: HostingRegion | None
    model_type: ModelType | None
    scenario: Scenario | None = None  # optional: most questions describe a plan, not an incident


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


def complete_params(answer: ComplianceParams, question: str) -> dict[str, str]:
    """The compliance parameters of an ``extract_params`` answer, or ``{}`` when one of the three is missing.

    ``scenario`` is ``incident`` only when the answer says so and ``question`` has incident
    wording, else ``planned_solution``.
    """
    if answer.data_type is None or answer.hosting_region is None or answer.model_type is None:
        return {}
    incident = answer.scenario == "incident" and _INCIDENT_CUE.search(question) is not None
    return {
        "data_type": answer.data_type,
        "hosting_region": answer.hosting_region,
        "model_type": answer.model_type,
        "scenario": "incident" if incident else DEFAULT_SCENARIO,
    }


def unstated_params(question: str) -> list[str]:
    """The compliance parameters the question does not mention at all."""
    return [name for name, cue in _PARAM_CUES.items() if not cue.search(question)]
