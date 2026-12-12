"""Deterministic compliance check.

:func:`check_compliance` evaluates a :class:`Workload` (a planned solution or an incident)
against governance rules (:mod:`.rules`). It is a pure function of its arguments: no LLM,
no I/O, and the rules are passed in::

    check_compliance(
        Workload(data_type="customer_pii", hosting_region="us-east", model_type="third_party_api"),
        load_rules(),
    )

Result::

    {"status": "pass" | "fail",
     "results": [{"rule_id", "passed", "explanation", "source"}, ...]}

Rules whose ``when`` does not match are omitted; the status is ``fail`` when any evaluated
rule fails. Result order follows the rules.

:data:`compliance_tool` is the LangChain tool the workflow calls: the
adapter at the edge that takes the parameters as strings, checks them against the shipped
rules, and returns a missing or unsupported value as data rather than raising::

    {"error": "invalid_parameter", "parameter": <name>, "allowed_values": [...],
     "message": <readable sentence>}
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Literal, TypedDict

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ValidationError

from .rules import ALLOWED_VALUES, DataType, HostingRegion, Matcher, ModelType, Rule, Scenario, load_rules

DEFAULT_SCENARIO: Scenario = "planned_solution"


class Workload(BaseModel):
    """A planned solution or an incident, as the compliance check sees it."""

    data_type: DataType
    hosting_region: HostingRegion
    model_type: ModelType
    scenario: Scenario = DEFAULT_SCENARIO


class RuleResult(TypedDict):
    """The outcome of one evaluated rule."""

    rule_id: str
    passed: bool
    explanation: str
    source: str


class ComplianceResult(TypedDict):
    """The verdict of a compliance check and the rules behind it."""

    status: Literal["pass", "fail"]
    results: list[RuleResult]


class InvalidParameter(TypedDict):
    """The tool's answer to a missing or unsupported parameter."""

    error: Literal["invalid_parameter"]
    parameter: str
    allowed_values: list[str]
    message: str


def _matches(matcher: Matcher, values: Mapping[str, str]) -> bool:
    """True when every field in ``matcher`` has one of its listed values."""
    return all(values[field] in allowed for field, allowed in matcher.items())


def check_compliance(workload: Workload, rules: Iterable[Rule]) -> ComplianceResult:
    """Evaluate the rules that apply to ``workload``; ``fail`` when any of them fails."""
    values = workload.model_dump()
    results = [
        RuleResult(
            rule_id=rule.id,
            passed=_matches(rule.require, values),
            explanation=rule.explanation,
            source=rule.source,
        )
        for rule in rules
        if _matches(rule.when, values)
    ]
    status: Literal["pass", "fail"] = "pass" if all(r["passed"] for r in results) else "fail"
    return ComplianceResult(status=status, results=results)


def _invalid(parameter: str, value: object) -> InvalidParameter:
    allowed = ALLOWED_VALUES[parameter]
    shown = "missing" if value in (None, "") else f"{value!r} is not supported"
    return InvalidParameter(
        error="invalid_parameter",
        parameter=parameter,
        allowed_values=list(allowed),
        message=f"Invalid parameter '{parameter}': {shown}. Allowed values: {', '.join(allowed)}.",
    )


def check_parameters(
    data_type: str | None = None,
    hosting_region: str | None = None,
    model_type: str | None = None,
    scenario: str | None = DEFAULT_SCENARIO,
) -> ComplianceResult | InvalidParameter:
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
    try:
        workload = Workload.model_validate(params)
    except ValidationError as exc:
        parameter = str(exc.errors()[0]["loc"][0])  # fields validate in order: report the first bad one
        return _invalid(parameter, params[parameter])
    return check_compliance(workload, load_rules())


compliance_tool = StructuredTool.from_function(
    func=check_parameters,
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
