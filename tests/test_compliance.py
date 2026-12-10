"""USR-002-02: deterministic compliance-check tool and its rules file."""
import copy
from pathlib import Path

import pytest
import yaml

from govassist import config

ALLOWED = {
    "data_type": ["public", "internal", "customer_pii"],
    "hosting_region": ["eu-west", "eu-central", "us-east", "ap-south"],
    "model_type": ["self_hosted", "third_party_api"],
    "scenario": ["planned_solution", "incident"],
}
FAILING = {"data_type": "customer_pii", "hosting_region": "us-east", "model_type": "third_party_api"}
PASSING = {"data_type": "public", "hosting_region": "eu-west", "model_type": "self_hosted"}
RESULT_KEYS = {"rule_id", "passed", "explanation", "source"}
KB = config.REPO_ROOT / "data" / "kb"


@pytest.fixture
def check():
    from govassist.compliance.tool import check_compliance

    return check_compliance


def _rules():
    from govassist.compliance.tool import RULES_PATH

    return yaml.safe_load(RULES_PATH.read_text(encoding="utf-8"))["rules"]


def _kb_file_exists(name):
    return any(KB.rglob(name))


# ---- USR-002-02/AC-1: failing solution cites the rules it breaks -------------------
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
    # customer PII self-hosted in a non-EU region: AI-03 passes, DR-01 fails
    result = check("customer_pii", "ap-south", "self_hosted")
    by_id = {r["rule_id"]: r["passed"] for r in result["results"]}
    assert by_id["DR-01"] is False
    assert by_id["SEC-02"] is True
    assert result["status"] == "fail"


# ---- USR-002-02/AC-2: compliant solution passes ------------------------------------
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
    assert "DR-01" in {r["rule_id"] for r in result["results"] if not r["passed"]}


# ---- USR-002-02/AC-3: invalid or missing input is rejected clearly -----------------
@pytest.mark.parametrize("parameter", ["data_type", "hosting_region", "model_type"])
@pytest.mark.parametrize("value", ["mars-north", None, ""])
def test_invalid_or_missing_parameter_returns_validation_error(check, parameter, value):
    params = {**PASSING, parameter: value}
    result = check(**params)
    assert result["error"] == "invalid_parameter"
    assert result["parameter"] == parameter
    assert result["allowed_values"] == ALLOWED[parameter]
    assert "status" not in result and "results" not in result


@pytest.mark.parametrize("parameter", ["data_type", "hosting_region", "model_type"])
def test_parameter_left_out_of_a_tool_call_returns_validation_error(check, parameter):
    params = {k: v for k, v in PASSING.items() if k != parameter}
    result = check.invoke(params)
    assert result["error"] == "invalid_parameter"
    assert result["parameter"] == parameter
    assert result["allowed_values"] == ALLOWED[parameter]
    assert "status" not in result


def test_unsupported_scenario_returns_validation_error(check):
    result = check(**PASSING, scenario="audit")
    assert result["error"] == "invalid_parameter"
    assert result["parameter"] == "scenario"
    assert result["allowed_values"] == ALLOWED["scenario"]
    assert "status" not in result


def test_validation_error_message_names_parameter_and_allowed_values(check):
    result = check("customer_pii", "mars-north", "self_hosted")
    assert "hosting_region" in result["message"]
    for value in ALLOWED["hosting_region"]:
        assert value in result["message"]


# ---- Task checks (d), (e): determinism and LangChain tool --------------------------
def test_same_input_gives_same_output(check):
    first = check(**FAILING)
    snapshot = copy.deepcopy(first)
    assert check(**FAILING) == snapshot
    assert check(**PASSING) == check(**PASSING)


def test_mutating_a_result_does_not_leak_into_the_next_call(check):
    first = check(**FAILING)
    first["results"][0]["explanation"] = "tampered"
    first["results"].clear()
    assert check(**FAILING)["results"]


def test_tool_works_through_langchain_invoke(check):
    assert check.name == "check_compliance"
    assert check.description
    via_tool = check.invoke(dict(FAILING))
    assert via_tool == check(**FAILING)
    assert check.invoke({**PASSING, "scenario": "incident"})["status"] == "pass"


# ---- Rules file: 8-12 rules, required fields, sources exist, no eval ---------------
def test_rules_file_has_8_to_12_well_formed_rules():
    rules = _rules()
    assert 8 <= len(rules) <= 12
    ids = [r["id"] for r in rules]
    assert len(ids) == len(set(ids))
    assert {"DR-01", "AI-03", "SEC-02"} <= set(ids)
    for rule in rules:
        assert set(rule) == {"id", "applies_when", "violated_when", "explanation", "source"}
        assert rule["explanation"].strip()
        for matcher in ("applies_when", "violated_when"):
            assert isinstance(rule[matcher], dict)
            for field, values in rule[matcher].items():
                assert field in ALLOWED, f"{rule['id']}: unknown field {field}"
                assert isinstance(values, list) and values
                assert set(values) <= set(ALLOWED[field]), f"{rule['id']}: bad value in {field}"
        assert rule["violated_when"], f"{rule['id']}: a rule that cannot be violated checks nothing"


def test_every_rule_source_is_a_file_in_the_knowledge_base():
    for rule in _rules():
        assert _kb_file_exists(rule["source"]), f"{rule['id']}: {rule['source']} not under data/kb"


def test_tool_does_not_use_eval():
    from govassist.compliance import tool

    source = Path(tool.__file__).read_text(encoding="utf-8")
    assert "eval(" not in source and "exec(" not in source
