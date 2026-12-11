"""Reading the ``decompose`` and ``extract_params`` answers of the LLM.

A compliance parameter also counts only when the question itself states it: llama3.2:3b
filled in all three (public, eu-west, third_party_api) for "How do I configure a
Kubernetes horizontal pod autoscaler?", and the tool then judged a plan nobody described.
"""

from __future__ import annotations

import re

from govassist.core import config

from ..compliance.tool import ALLOWED_VALUES
from ..llm_output import first_json_value

COMPLIANCE_PARAMS = ("data_type", "hosting_region", "model_type")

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


def parse_subtasks(raw: str) -> list[str] | None:
    """The non-empty sub-task strings of a ``decompose`` answer (at most ``MAX_SUBTASKS``), or None."""
    items = first_json_value(raw, "[")
    if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
        return None
    subtasks = [item.strip() for item in items if item.strip()]
    return subtasks[: config.MAX_SUBTASKS] or None


def parse_params(raw: str) -> dict[str, str]:
    """All three compliance parameters of an ``extract_params`` answer, normalised and valid, or ``{}``."""
    data = first_json_value(raw, "{")
    if not isinstance(data, dict):
        return {}
    params = {}
    for name in COMPLIANCE_PARAMS:
        value = data.get(name)
        if not isinstance(value, str) or value.strip().lower() not in ALLOWED_VALUES[name]:
            return {}
        params[name] = value.strip().lower()
    return params


def unstated_params(question: str) -> list[str]:
    """The compliance parameters the question does not mention at all."""
    return [name for name, cue in _PARAM_CUES.items() if not cue.search(question)]
