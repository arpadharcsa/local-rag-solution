"""Deterministic compliance check, its LangChain tool and its rules file."""

import copy
import re
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from tests.support.helpers import KB_DIR, RULES_FILE

ALLOWED = {
    "data_type": ["public", "internal", "customer_pii"],
    "hosting_region": ["eu-west", "eu-central", "us-east", "ap-south"],
    "model_type": ["self_hosted", "third_party_api"],
    "scenario": ["planned_solution", "incident"],
}
FAILING = {"data_type": "customer_pii", "hosting_region": "us-east", "model_type": "third_party_api"}
PASSING = {"data_type": "public", "hosting_region": "eu-west", "model_type": "self_hosted"}
RESULT_KEYS = {"rule_id", "passed", "explanation", "source"}
VALID_RULE = {
    "id": "T-1",
    "when": {"data_type": ["customer_pii"]},
    "require": {"hosting_region": ["eu-west"]},
    "explanation": "test rule",
    "source": "data-residency-policy.md",
}


@pytest.fixture
def check():
    """``check_compliance`` on the shipped rules, with the workload given as keyword strings."""
    from govassist.api.tools.compliance.check import Workload, check_compliance
    from govassist.api.tools.compliance.rules import load_rules

    def _check(data_type, hosting_region, model_type, scenario="planned_solution"):
        workload = Workload(
            data_type=data_type, hosting_region=hosting_region, model_type=model_type, scenario=scenario
        )
        return check_compliance(workload, load_rules(RULES_FILE))

    return _check


@pytest.fixture
def tool():
    from govassist.api.tools import compliance_tool

    return compliance_tool


def _kb_file_exists(name):
    return any(KB_DIR.rglob(name))


def _write_rules(tmp_path, *rules):
    path = tmp_path / "rules.yaml"
    path.write_text(yaml.safe_dump({"rules": list(rules)}), encoding="utf-8")
    return path


# ---- a failing solution cites the rules it breaks -------------------
def test_non_compliant_solution_fails_and_cites_each_broken_rule(check):
    result = check(**FAILING)
    assert result["status"] == "fail"
    failed = [r for r in result["results"] if r["passed"] is False]
    assert {"DR-01", "AI-03", "SEC-02"} <= {r["rule_id"] for r in failed}
    for r in result["results"]:
        assert set(r) == RESULT_KEYS
    for r in failed:
        assert r["rule_id"]
        assert r["explanation"].strip()
        assert _kb_file_exists(r["source"]), r["source"]


def test_one_failed_rule_is_enough_to_fail_overall(check):
    # customer PII self-hosted in a non-EU region: SEC-02 passes, DR-01 fails
    result = check("customer_pii", "ap-south", "self_hosted")
    by_id = {r["rule_id"]: r["passed"] for r in result["results"]}
    assert by_id["DR-01"] is False
    assert by_id["SEC-02"] is True
    assert result["status"] == "fail"


# ---- a compliant solution passes ------------------------------------
def test_compliant_solution_passes_with_evaluated_rules_and_no_failures(check):
    result = check(**PASSING)
    assert result["status"] == "pass"
    assert result["results"], "the evaluated rules must be listed"
    assert all(r["passed"] is True for r in result["results"])
    assert all(set(r) == RESULT_KEYS for r in result["results"])


def test_not_applicable_rules_are_omitted(check):
    # DR-01, AI-03 and SEC-02 only concern customer PII or third-party models
    ids = {r["rule_id"] for r in check(**PASSING)["results"]}
    assert not ids & {"DR-01", "AI-03", "SEC-02"}


def test_customer_pii_in_the_eu_on_a_self_hosted_model_passes(check):
    result = check("customer_pii", "eu-central", "self_hosted")
    assert result["status"] == "pass"
    assert "DR-01" in {r["rule_id"] for r in result["results"]}


def test_incident_scenario_is_accepted_and_evaluated(check):
    result = check(**FAILING, scenario="incident")
    assert result["status"] == "fail"
    assert {"DR-01", "IR-01", "IR-02"} <= {r["rule_id"] for r in result["results"] if not r["passed"]}


# ---- The check is a pure function of the workload and the rules it is given ---------
def test_only_the_rules_passed_in_are_evaluated():
    from govassist.api.tools.compliance.check import Workload, check_compliance
    from govassist.api.tools.compliance.rules import Rule

    rule = Rule(**{**VALID_RULE, "when": {}, "require": {"model_type": ["self_hosted"]}})
    result = check_compliance(Workload(**FAILING), [rule])
    assert result == {
        "status": "fail",
        "results": [{"rule_id": "T-1", "passed": False, "explanation": "test rule", "source": VALID_RULE["source"]}],
    }


def test_a_value_a_rule_does_not_allow_fails_it():
    from govassist.api.tools.compliance.check import Workload, check_compliance
    from govassist.api.tools.compliance.rules import Rule

    eu_west_only = Rule(**{**VALID_RULE, "when": {}})
    workload = Workload(**{**PASSING, "hosting_region": "eu-central"})
    assert check_compliance(workload, [eu_west_only])["status"] == "fail"


def test_no_applicable_rule_passes_with_nothing_evaluated():
    from govassist.api.tools.compliance.check import Workload, check_compliance
    from govassist.api.tools.compliance.rules import Rule

    pii_only = Rule(**VALID_RULE)
    assert check_compliance(Workload(**PASSING), [pii_only]) == {"status": "pass", "results": []}


# ---- invalid or missing input is rejected clearly -----------------
@pytest.mark.parametrize("parameter", ["data_type", "hosting_region", "model_type", "scenario"])
@pytest.mark.parametrize("value", ["mars-north", None, ""])
def test_an_unsupported_value_is_refused_with_the_allowed_ones(tool, parameter, value):
    with pytest.raises(ValidationError) as refusal:
        tool.invoke({**PASSING, parameter: value})

    (error,) = refusal.value.errors()
    assert error["loc"] == (parameter,)
    assert all(allowed in error["msg"] for allowed in ALLOWED[parameter])


@pytest.mark.parametrize("parameter", ["data_type", "hosting_region", "model_type"])
def test_a_parameter_left_out_of_a_tool_call_is_refused(tool, parameter):
    with pytest.raises(ValidationError) as refusal:
        tool.invoke({name: value for name, value in PASSING.items() if name != parameter})

    (error,) = refusal.value.errors()
    assert error["loc"] == (parameter,) and error["type"] == "missing"


# ---- determinism and LangChain tool --------------------------
def test_same_input_gives_same_output(check):
    first = check(**FAILING)
    snapshot = copy.deepcopy(first)
    assert check(**FAILING) == snapshot
    assert check(**PASSING) == check(**PASSING)


def test_mutating_a_result_does_not_leak_into_the_next_call(check):
    first = check(**FAILING)
    first["results"][0]["explanation"] = "tampered"
    first["results"].clear()
    assert check(**FAILING)["results"][0]["explanation"] != "tampered"


def test_tool_works_through_langchain_invoke(check, tool):
    assert tool.name == "check_compliance"
    assert tool.description
    assert tool.invoke(dict(FAILING)) == check(**FAILING)
    assert tool.invoke({**PASSING, "scenario": "incident"})["status"] == "pass"


# ---- Rules file: 8-12 valid rules, sources exist, no eval ---------------------------
def test_shipped_rules_file_has_8_to_12_valid_rules():
    from govassist.api.tools.compliance.rules import load_rules

    rules = load_rules(RULES_FILE)  # raises ValidationError on any malformed rule
    assert 8 <= len(rules) <= 12
    assert {"DR-01", "AI-03", "SEC-02"} <= {rule.id for rule in rules}
    assert all(rule.explanation.strip() for rule in rules)


def test_every_rule_source_is_a_file_in_the_knowledge_base():
    from govassist.api.tools.compliance.rules import load_rules

    for rule in load_rules(RULES_FILE):
        assert _kb_file_exists(rule.source), f"{rule.id}: {rule.source} not under data/kb"


def test_a_valid_rules_file_loads_as_rules(tmp_path):
    from govassist.api.tools.compliance.rules import load_rules

    (rule,) = load_rules(_write_rules(tmp_path, VALID_RULE))
    assert rule.id == "T-1"
    assert rule.when.data_type == {"customer_pii"} and rule.require.hosting_region == {"eu-west"}
    assert rule.require.data_type == set(ALLOWED["data_type"])  # a field it does not list is not constrained


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"when": {"hosting_regon": ["eu-west"]}}, "rules.0.when.hosting_regon"),
        ({"require": {"hosting_region": ["eu_west"]}}, "input_value='eu_west'"),
        ({"require": {"hosting_region": []}}, "should have at least 1 item"),
        ({"require": {"hosting_region": None}}, "should be a valid frozenset"),
        ({"require": {}}, "checks nothing"),
        ({"when": ["customer_pii"]}, "rules.0.when"),
        ({"severity": "high"}, "rules.0.severity"),
    ],
)
def test_a_malformed_rule_is_refused_with_its_problem(tmp_path, change, message):
    from govassist.api.tools.compliance.rules import load_rules

    with pytest.raises(ValidationError, match=re.escape(message)):
        load_rules(_write_rules(tmp_path, {**VALID_RULE, **change}))


def test_the_tool_checks_against_the_rules_file_the_setting_names(monkeypatch, tmp_path, tool):
    monkeypatch.setenv("GOVASSIST_RULES_FILE", str(_write_rules(tmp_path, VALID_RULE)))

    result = tool.invoke({"data_type": "customer_pii", "hosting_region": "us-east", "model_type": "self_hosted"})

    assert [rule["rule_id"] for rule in result["results"]] == ["T-1"]


def test_a_duplicate_rule_id_is_refused(tmp_path):
    from govassist.api.tools.compliance.rules import load_rules

    with pytest.raises(ValidationError, match="duplicate rule id: T-1"):
        load_rules(_write_rules(tmp_path, VALID_RULE, VALID_RULE))


def test_compliance_code_does_not_use_eval():
    from govassist.api.tools.compliance import check, rules, tool

    for module in (rules, check, tool):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "eval(" not in source and "exec(" not in source
