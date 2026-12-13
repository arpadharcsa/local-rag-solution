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

:data:`compliance_tool` is the LangChain tool the LLM calls: it checks a workload against the
shipped rules. Its description and the field descriptions of :class:`Workload` are what the model
reads, so they are prompt text: run the evaluation again after changing one. A missing or
unsupported parameter raises ``pydantic.ValidationError``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal, TypedDict

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from .rules import Conditions, DataType, HostingRegion, ModelType, Rule, Scenario, load_rules

DEFAULT_SCENARIO: Scenario = "planned_solution"


class Workload(BaseModel):
    """A planned solution or an incident, as the compliance check sees it."""

    data_type: DataType = Field(
        description="The data involved: customer_pii whenever it is customer data or personal data."
    )
    hosting_region: HostingRegion = Field(
        description=(
            "Where the workload runs or the data is stored. EU: eu-west or eu-central. US: us-east. "
            "India, Asia, or a non-EU region without a name: ap-south."
        )
    )
    model_type: ModelType = Field(
        description="self_hosted for a model we run ourselves, third_party_api for an external provider's model."
    )
    scenario: Scenario = Field(
        DEFAULT_SCENARIO,
        description=(
            "incident only when the question describes something that already happened, such as data exposed "
            "or sent where it must not be."
        ),
    )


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


def _matches(conditions: Conditions, workload: Workload) -> bool:
    """True when every field of ``workload`` has one of the values ``conditions`` lists for it."""
    return all(getattr(workload, field) in allowed for field, allowed in conditions)


def check_compliance(workload: Workload, rules: Iterable[Rule]) -> ComplianceResult:
    """Evaluate the rules that apply to ``workload``; ``fail`` when any of them fails."""
    results = [
        RuleResult(
            rule_id=rule.id,
            passed=_matches(rule.require, workload),
            explanation=rule.explanation,
            source=rule.source,
        )
        for rule in rules
        if _matches(rule.when, workload)
    ]
    status: Literal["pass", "fail"] = "pass" if all(r["passed"] for r in results) else "fail"
    return ComplianceResult(status=status, results=results)


def _check_against_shipped_rules(**parameters: str) -> ComplianceResult:
    return check_compliance(Workload.model_validate(parameters), load_rules())


compliance_tool = StructuredTool.from_function(
    func=_check_against_shipped_rules,
    name="check_compliance",
    args_schema=Workload,
    description=(
        "Check a planned solution or an incident against the company's governance rules. "
        "Returns pass or fail with the rules behind it."
    ),
)
