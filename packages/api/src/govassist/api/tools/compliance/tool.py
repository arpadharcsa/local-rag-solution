"""The compliance tool: :data:`compliance_tool`, the LangChain tool ``check_compliance``.

The LLM calls it with a :class:`~.check.Workload`; it runs the pure
:func:`~.check.check_compliance` against the rules of the configured
rules file (``GOVASSIST_RULES_FILE``). The tool's description is what the model reads, so it is
prompt text: run the evaluation again after changing it. A missing or unsupported parameter
raises ``pydantic.ValidationError``.
"""

from __future__ import annotations

from langchain_core.tools import StructuredTool

from govassist.core import config

from .check import ComplianceResult, Workload, check_compliance
from .rules import load_rules


def check_against_configured_rules(**parameters: str) -> ComplianceResult:
    """Check the workload ``parameters`` describe against the rules of the configured rules file."""
    return check_compliance(Workload.model_validate(parameters), load_rules(config.get_settings().rules_file))


compliance_tool = StructuredTool.from_function(
    func=check_against_configured_rules,
    name="check_compliance",
    args_schema=Workload,
    description=(
        "Check a planned solution or an incident against the company's governance rules. "
        "Returns pass or fail with the rules behind it."
    ),
)
