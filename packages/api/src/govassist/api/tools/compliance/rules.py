"""The governance rules of the compliance check, read and validated from the rules file.

The file is ``data/rules/compliance-rules.yaml`` (setting ``GOVASSIST_RULES_FILE``): the rules are
governance content that cites the knowledge base, so they live beside it, not in the code.

A rule is an allow-list::

    - id: DR-01
      when:    {data_type: [customer_pii]}                # the workloads it applies to ({} = all)
      require: {hosting_region: [eu-west, eu-central]}    # the values those workloads may have
      explanation: Customer PII is hosted only in EU regions.
      source: data-residency-policy.md                    # a file under data/kb/

It passes when every ``require`` field has one of its listed values. Listing what is
allowed rather than what is forbidden makes the check fail closed: a value added to the
vocabulary below fails every rule that constrains its field until a rule allows it.

:func:`load_rules` validates the file against these models, so a broken file stops the API at
startup instead of silently never matching.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

DataType = Literal["public", "internal", "customer_pii"]
HostingRegion = Literal["eu-west", "eu-central", "us-east", "ap-south"]
ModelType = Literal["self_hosted", "third_party_api"]
Scenario = Literal["planned_solution", "incident"]


class Conditions(BaseModel):
    """The values a rule lists per workload field; a field it does not list may have any value."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    data_type: frozenset[DataType] = Field(frozenset(get_args(DataType)), min_length=1)
    hosting_region: frozenset[HostingRegion] = Field(frozenset(get_args(HostingRegion)), min_length=1)
    model_type: frozenset[ModelType] = Field(frozenset(get_args(ModelType)), min_length=1)
    scenario: frozenset[Scenario] = Field(frozenset(get_args(Scenario)), min_length=1)


class Rule(BaseModel):
    """One governance rule: workloads matching ``when`` must match ``require``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    when: Conditions
    require: Conditions
    explanation: str
    source: str

    @model_validator(mode="after")
    def _requires_something(self) -> Rule:
        if not self.require.model_fields_set:
            raise ValueError(f"{self.id}: 'require' is empty, so the rule checks nothing")
        return self


class RulesFile(BaseModel):
    """The content of the rules file."""

    rules: tuple[Rule, ...]

    @model_validator(mode="after")
    def _ids_are_unique(self) -> RulesFile:
        ids = [rule.id for rule in self.rules]
        duplicates = sorted({rule_id for rule_id in ids if ids.count(rule_id) > 1})
        if duplicates:
            raise ValueError(f"duplicate rule id: {', '.join(duplicates)}")
        return self


@lru_cache
def load_rules(path: Path) -> tuple[Rule, ...]:
    """The rules of the file ``path``, read once per path.

    Raises ``pydantic.ValidationError``, which names the position and the problem, for a malformed file.
    """
    return RulesFile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8"))).rules
