"""The governance rules of the compliance check, read and validated from ``rules.yaml``.

A rule is an allow-list::

    - id: DR-01
      when:    {data_type: [customer_pii]}                # the workloads it applies to ({} = all)
      require: {hosting_region: [eu-west, eu-central]}    # the values those workloads may have
      explanation: Customer PII is hosted only in EU regions.
      source: data-residency-policy.md                    # a file under data/kb/

It passes when every ``require`` field has one of its listed values. Listing what is
allowed rather than what is forbidden makes the check fail closed: a value added to the
vocabulary below fails every rule that constrains its field until a rule allows it.

:func:`load_rules` checks the file against the vocabulary and raises
:class:`RulesFileError` on the first problem, so a broken file stops the API at startup
instead of silently never matching.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal, get_args

import yaml

DataType = Literal["public", "internal", "customer_pii"]
HostingRegion = Literal["eu-west", "eu-central", "us-east", "ap-south"]
ModelType = Literal["self_hosted", "third_party_api"]
Scenario = Literal["planned_solution", "incident"]

# field -> its allowed values: the vocabulary rules and workloads are written in
ALLOWED_VALUES: dict[str, list[str]] = {
    "data_type": list(get_args(DataType)),
    "hosting_region": list(get_args(HostingRegion)),
    "model_type": list(get_args(ModelType)),
    "scenario": list(get_args(Scenario)),
}
RULES_PATH = Path(__file__).with_name("rules.yaml")
RULE_KEYS = {"id", "when", "require", "explanation", "source"}

Matcher = Mapping[str, frozenset[str]]


class RulesFileError(ValueError):
    """The rules file is malformed; the message names the rule and the problem."""


@dataclass(frozen=True)
class Rule:
    """One governance rule: workloads matching ``when`` must match ``require``."""

    id: str
    when: Matcher
    require: Matcher
    explanation: str
    source: str


def _matcher(rule_id: str, key: str, raw: object) -> dict[str, frozenset[str]]:
    if not isinstance(raw, dict):
        raise RulesFileError(f"{rule_id}: '{key}' must be a mapping of field -> values")
    matcher: dict[str, frozenset[str]] = {}
    for field, values in raw.items():
        if field not in ALLOWED_VALUES:
            raise RulesFileError(f"{rule_id}: unknown field '{field}' in '{key}'")
        if not isinstance(values, list) or not values:
            raise RulesFileError(f"{rule_id}: '{key}.{field}' must be a non-empty list")
        unknown = sorted(set(values) - set(ALLOWED_VALUES[field]))
        if unknown:
            raise RulesFileError(f"{rule_id}: unknown value(s) {unknown} in '{key}.{field}'")
        matcher[field] = frozenset(values)
    return matcher


def _rule(raw: object) -> Rule:
    if not isinstance(raw, dict) or set(raw) != RULE_KEYS:
        raise RulesFileError(f"every rule needs exactly the keys {sorted(RULE_KEYS)}: {raw!r}")
    rule_id = str(raw["id"])
    require = _matcher(rule_id, "require", raw["require"])
    if not require:
        raise RulesFileError(f"{rule_id}: 'require' is empty, so the rule checks nothing")
    return Rule(
        id=rule_id,
        when=_matcher(rule_id, "when", raw["when"]),
        require=require,
        explanation=str(raw["explanation"]),
        source=str(raw["source"]),
    )


@lru_cache
def load_rules(path: Path = RULES_PATH) -> tuple[Rule, ...]:
    """The validated rules of ``path`` (default: the shipped ``rules.yaml``), read once per path.

    Raises:
        RulesFileError: a rule has missing or extra keys, an unknown field or value, an
            empty ``require``, or an id another rule already uses.

    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("rules"), list):
        raise RulesFileError(f"{path.name}: expected a top-level 'rules' list")
    rules = tuple(_rule(raw) for raw in data["rules"])
    seen: set[str] = set()
    for rule in rules:
        if rule.id in seen:
            raise RulesFileError(f"{rule.id}: duplicate rule id")
        seen.add(rule.id)
    return rules
