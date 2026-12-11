"""Deterministic compliance-check tool (USR-002-02).

``check_compliance(data_type, hosting_region, model_type, scenario="planned_solution")``
evaluates a planned solution or an incident against the rules in ``rules.yaml``. It is a
pure function of its arguments (no LLM, no I/O after the rules are loaded once) and is
also a LangChain tool, so both work::

    check_compliance("customer_pii", "us-east", "third_party_api")
    check_compliance.invoke({"data_type": "customer_pii", ...})

Result on valid input::

    {"status": "pass" | "fail",
     "results": [{"rule_id", "passed", "explanation", "source"}, ...]}

Rules whose ``applies_when`` does not match are omitted; the status is ``fail`` when any
evaluated rule fails. Result order follows the rules file.

Result on a missing or unsupported value (no ``status`` key)::

    {"error": "invalid_parameter", "parameter": <name>, "allowed_values": [...],
     "message": <readable sentence>}
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, get_args

import yaml
from langchain_core.tools import StructuredTool

RULES_PATH = Path(__file__).with_name("rules.yaml")

DataType = Literal["public", "internal", "customer_pii"]
HostingRegion = Literal["eu-west", "eu-central", "us-east", "ap-south"]
ModelType = Literal["self_hosted", "third_party_api"]
Scenario = Literal["planned_solution", "incident"]
ALLOWED_VALUES: dict[str, list[str]] = {
    "data_type": list(get_args(DataType)),
    "hosting_region": list(get_args(HostingRegion)),
    "model_type": list(get_args(ModelType)),
    "scenario": list(get_args(Scenario)),
}
DEFAULT_SCENARIO = "planned_solution"


@lru_cache(maxsize=1)
def load_rules() -> tuple[dict[str, Any], ...]:
    """The rules from ``rules.yaml``, read once. Treat the returned dicts as read-only."""
    data = yaml.safe_load(RULES_PATH.read_text(encoding="utf-8"))
    return tuple(data["rules"])


def _matches(matcher: dict[str, list[str]], params: dict[str, str]) -> bool:
    """True when every field in ``matcher`` has one of its listed values."""
    return all(params[field] in values for field, values in matcher.items())


def _invalid(parameter: str, value: object) -> dict[str, Any]:
    allowed = ALLOWED_VALUES[parameter]
    shown = "missing" if value in (None, "") else f"{value!r} is not supported"
    return {
        "error": "invalid_parameter",
        "parameter": parameter,
        "allowed_values": list(allowed),
        "message": f"Invalid parameter '{parameter}': {shown}. Allowed values: {', '.join(allowed)}.",
    }


def _check_compliance(
    data_type: str | None = None,
    hosting_region: str | None = None,
    model_type: str | None = None,
    scenario: str | None = DEFAULT_SCENARIO,
) -> dict[str, Any]:
    """Check a planned solution or incident against the governance rules.

    Args:
        data_type: public, internal or customer_pii.
        hosting_region: eu-west, eu-central, us-east or ap-south.
        model_type: self_hosted or third_party_api.
        scenario: planned_solution (default) or incident.

    """
    params = {
        "data_type": data_type,
        "hosting_region": hosting_region,
        "model_type": model_type,
        "scenario": DEFAULT_SCENARIO if scenario is None else scenario,
    }
    for name, value in params.items():
        if value not in ALLOWED_VALUES[name]:
            return _invalid(name, value)
    valid: dict[str, str] = {k: str(v) for k, v in params.items()}

    results = [
        {
            "rule_id": rule["id"],
            "passed": not _matches(rule["violated_when"], valid),
            "explanation": rule["explanation"],
            "source": rule["source"],
        }
        for rule in load_rules()
        if _matches(rule["applies_when"], valid)
    ]
    status = "pass" if all(r["passed"] for r in results) else "fail"
    return {"status": status, "results": results}


class _CallableTool(StructuredTool):
    """A LangChain tool that can also be called like the plain function it wraps."""

    def __call__(self, *args: str | None, **kwargs: str | None) -> dict[str, Any]:
        return self.func(*args, **kwargs)  # type: ignore[misc]  # func is set by from_function


check_compliance = _CallableTool.from_function(
    func=_check_compliance,
    name="check_compliance",
    description=(
        "Deterministic governance compliance check for a planned solution or an incident. "
        "Takes data_type (public | internal | customer_pii), hosting_region "
        "(eu-west | eu-central | us-east | ap-south), model_type (self_hosted | "
        "third_party_api) and optional scenario (planned_solution | incident). Returns "
        "{status: pass|fail, results: [{rule_id, passed, explanation, source}]}, or "
        "{error: 'invalid_parameter', parameter, allowed_values} for a bad or missing value."
    ),
)
