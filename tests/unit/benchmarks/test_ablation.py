"""benchmarks/eval/ablation.py: switch handling and the comparison table (workflow replaced by fakes)."""

import os

import pytest
import yaml

from benchmarks.eval import ablation


def _item(i, category="single-topic"):
    item = {
        "id": f"Q{i:02d}",
        "question": f"question {i}",
        "category": category,
        "expected_keywords": ["residency"],
        "expected_sources": ["a.md"],
    }
    if category == "out-of-scope":
        item.update(expected_keywords=[], expected_sources=[])
    return item


def test_switches_are_set_inside_the_block_and_restored_after(monkeypatch):
    monkeypatch.setenv("GOVASSIST_DECOMPOSE", "on")
    monkeypatch.delenv("GOVASSIST_RULE_EVIDENCE", raising=False)
    with ablation.switches({"GOVASSIST_RULE_EVIDENCE": "off"}):
        assert os.environ.get("GOVASSIST_DECOMPOSE") is None  # unset = on: a config starts from all-on
        assert os.environ["GOVASSIST_RULE_EVIDENCE"] == "off"
    assert os.environ["GOVASSIST_DECOMPOSE"] == "on" and "GOVASSIST_RULE_EVIDENCE" not in os.environ


def test_run_config_runs_under_its_switches_and_counts_llm_calls():
    seen = []

    def fake_run(question):
        seen.append(os.environ.get("GOVASSIST_DECOMPOSE"))
        return {
            "answer": "residency",
            "sources": [{"source": "a.md"}],
            "call_counts": {"llm.answer": 1, "llm.grade_batch": 2, "retrieval": 5},
        }

    result = ablation.run_config([_item(1), _item(2)], fake_run, {"GOVASSIST_DECOMPOSE": "off"})
    assert seen == ["off", "off"]
    assert result["llm_calls"] == 3.0  # only llm.* stages count
    assert result["in_scope"] == (1.0, 2) and result["workflow_recall"] == 1.0


def test_main_writes_one_row_per_configuration(tmp_path):
    questions = tmp_path / "q.yaml"
    questions.write_text(yaml.safe_dump([_item(1), _item(2, "out-of-scope")]), encoding="utf-8")
    out = tmp_path / "ablation.md"

    def fake_run(question):
        decomposed = os.environ.get("GOVASSIST_DECOMPOSE") != "off"
        if question == "question 2":
            return {"answer": "could not be answered", "sources": []}
        return {"answer": "residency" if decomposed else "nothing", "sources": [{"source": "a.md"}]}

    ablation.main(["--questions", str(questions), "--out", str(out)], run_fn=fake_run)
    text = out.read_text(encoding="utf-8")
    for label, _ in ablation.CONFIGS.values():
        assert f"| {label} |" in text
    assert "| Full agentic workflow | 1.00 |" in text
    assert "| No decomposition | 0.50 |" in text  # keywords missing without decomposition


def test_unknown_configuration_is_rejected():
    with pytest.raises(SystemExit):
        ablation.parse_args(["--configs", "full,nonsense"])
