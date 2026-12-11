"""Reading the ``decompose`` and ``extract_params`` answers of the LLM.

A compliance parameter also counts only when the question itself states it: llama3.2:3b
filled in all three (public, eu-west, third_party_api) for "How do I configure a
Kubernetes horizontal pod autoscaler?", and the tool then judged a plan nobody described.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, RootModel

from govassist.core import config

from ..compliance.tool import DataType, HostingRegion, ModelType


class Subtasks(RootModel[list[str]]):
    """The ``decompose`` answer: a JSON list of sub-task strings."""


class ComplianceParams(BaseModel):
    """The ``extract_params`` answer; ``None`` for a value the question does not determine."""

    data_type: DataType | None
    hosting_region: HostingRegion | None
    model_type: ModelType | None


# parameter -> wording that shows the question talks about it
_PARAM_CUES = {
    "data_type": re.compile(r"\bdata\b|\bpii\b|personal|customer", re.I),
    "hosting_region": re.compile(
        r"\bregions?\b|\beu\b|non[- ]eu|\bus\b|\b(?:us|eu|ap)[- ](?:east|west|central|south)\b|europe|"
        r"\basia\b|\bindia\b|united states|america|\bhost(?:s|ed|ing)? (?:it )?in\b",
        re.I,
    ),
    "model_type": re.compile(r"\bmodels?\b|\bllms?\b|\bapis?\b|self[- ]hosted|third[- ]party|openai|on[- ]prem", re.I),
}


def clean_subtasks(answer: Subtasks) -> list[str] | None:
    """The non-empty sub-tasks of a ``decompose`` answer (at most ``MAX_SUBTASKS``), or None."""
    subtasks = [item.strip() for item in answer.root if item.strip()]
    return subtasks[: config.MAX_SUBTASKS] or None


def complete_params(answer: ComplianceParams) -> dict[str, str]:
    """All three compliance parameters of an ``extract_params`` answer, or ``{}`` when one is missing."""
    params = answer.model_dump()
    return params if all(params.values()) else {}


def unstated_params(question: str) -> list[str]:
    """The compliance parameters the question does not mention at all."""
    return [name for name, cue in _PARAM_CUES.items() if not cue.search(question)]
