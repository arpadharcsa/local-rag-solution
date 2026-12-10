"""USR-003-01: the evaluation set, its scoring and the evaluation script.

``workflow.run`` is replaced by fakes (QA strategy: no real workflow needed for the
script's own logic); the question file is the committed ``eval/questions.yaml``.
"""
import csv
from pathlib import Path

import pytest
import yaml
from eval import run_eval, scoring

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "eval" / "questions.yaml"
KB_FILES = {p.name for p in (ROOT / "data" / "kb").rglob("*.md")}


def _state(answer, files):
    return {
        "answer": answer,
        "sources": [
            {"source": f, "section": "S", "doc_type": "policy", "label": f"{f} – S"} for f in files
        ],
    }


def _item(i, keywords=("residency",), sources=("data-residency-policy.md",)):
    return {
        "id": f"Q{i:02d}",
        "question": f"question {i}",
        "category": "single-topic",
        "expected_keywords": list(keywords),
        "expected_sources": list(sources),
    }


# --------------------------------------------------------------- AC-1: well-formed set
def test_question_file_is_well_formed():
    items = yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))
    assert isinstance(items, list) and 10 <= len(items) <= 20
    assert {i["category"] for i in items} == {"single-topic", "multi-topic", "compliance"}
    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids))
    for item in items:
        assert item["question"].strip()
        assert item["category"].strip()
        assert item["expected_keywords"] and all(k.strip() for k in item["expected_keywords"])
        assert item["expected_sources"], item["id"]
        for source in item["expected_sources"]:
            assert source in KB_FILES, f"{item['id']}: {source} is not a file under data/kb"


def test_load_questions_rejects_an_item_without_sources(tmp_path):
    bad = tmp_path / "q.yaml"
    bad.write_text(
        yaml.safe_dump([{"id": "Q1", "question": "q", "category": "single-topic",
                         "expected_keywords": ["a"], "expected_sources": []}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Q1"):
        run_eval.load_questions(bad)


# ---------------------------------------------------------------------- scoring
def test_scoring_two_of_four_keywords_and_one_of_two_sources_is_half():
    result = scoring.score_answer(
        answer="Customer PII stays in the EU REGION.",
        cited_sources=["data-residency-policy.md", "adr-012-eu-hosting-default.md"],
        expected_keywords=["eu region", "customer pii", "encryption", "retention"],
        expected_sources=["data-residency-policy.md", "ai-governance-policy.md"],
    )
    assert result["keyword_score"] == pytest.approx(0.5)
    assert result["source_score"] == pytest.approx(0.5)
    assert result["score"] == pytest.approx(0.5 * 0.5 + 0.5 * 0.5)


def test_keyword_matching_is_case_insensitive():
    assert scoring.keyword_fraction("THE Data-Residency POLICY", ["data-residency policy"]) == 1.0
    assert scoring.keyword_fraction("nothing here", ["policy"]) == 0.0


def test_full_and_zero_scores():
    full = scoring.score_answer("eu only", ["a.md"], ["EU"], ["a.md"])
    assert full["score"] == 1.0
    empty = scoring.score_answer("", [], ["EU"], ["a.md"])
    assert empty["score"] == 0.0


def test_cited_files_reads_workflow_sources():
    sources = _state("x", ["a.md", "b.md", "a.md"])["sources"]
    assert scoring.cited_files(sources) == ["a.md", "b.md"]


# ------------------------------------------------------------ AC-2: scored results
def test_evaluate_runs_every_question_through_the_workflow():
    calls = []

    def fake_run(question):
        calls.append(question)
        return _state("The residency rule applies.", ["data-residency-policy.md"])

    items = [_item(i) for i in range(1, 4)]
    rows = run_eval.evaluate(items, fake_run)
    assert calls == ["question 1", "question 2", "question 3"]
    assert [r["id"] for r in rows] == ["Q01", "Q02", "Q03"]
    assert all(r["score"] == 1.0 and r["error"] == "" for r in rows)
    assert run_eval.overall(rows) == 1.0


def test_main_prints_and_saves_the_table(tmp_path, capsys):
    questions = tmp_path / "q.yaml"
    questions.write_text(yaml.safe_dump([_item(1), _item(2, keywords=("residency", "absent"))]),
                         encoding="utf-8")
    md, csv_path = tmp_path / "results.md", tmp_path / "results.csv"

    code = run_eval.main(
        ["--questions", str(questions), "--out", str(md), "--csv", str(csv_path)],
        run_fn=lambda q: _state("residency", ["data-residency-policy.md"]),
    )

    assert code == 0
    printed = capsys.readouterr().out
    assert "Q01" in printed and "Q02" in printed and "Overall" in printed
    text = md.read_text(encoding="utf-8")
    assert "| Q01 |" in text and "| Q02 |" in text
    assert "Overall score: 0.88" in text  # (1.0 + 0.75) / 2 = 0.875
    assert "LLM mode: dummy" in text
    with csv_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["id"] for r in rows] == ["Q01", "Q02"]
    assert float(rows[1]["score"]) == pytest.approx(0.75)
    assert {"category", "keyword_score", "source_score", "score", "error"} <= set(rows[0])


def test_judge_is_off_by_default_and_optional(tmp_path):
    questions = tmp_path / "q.yaml"
    questions.write_text(yaml.safe_dump([_item(1)]), encoding="utf-8")
    md, csv_path = tmp_path / "r.md", tmp_path / "r.csv"
    run = lambda q: _state("residency", ["data-residency-policy.md"])

    run_eval.main(["--questions", str(questions), "--out", str(md), "--csv", str(csv_path)], run_fn=run)
    with csv_path.open(encoding="utf-8") as fh:
        assert next(csv.DictReader(fh))["judge"] == ""  # off by default: no LLM-as-judge call

    run_eval.main(["--questions", str(questions), "--out", str(md), "--csv", str(csv_path), "--judge"],
                  run_fn=run)
    with csv_path.open(encoding="utf-8") as fh:
        row = next(csv.DictReader(fh))
    assert row["judge"] == "yes"  # the dummy LLM grades "yes"
    assert float(row["score"]) == 1.0  # the judge never changes the deterministic score


# ------------------------------------------------- AC-3: a failing question scores 0
def test_failing_and_empty_questions_score_zero_and_the_run_continues(tmp_path):
    items = [_item(i) for i in range(1, 6)]
    questions = tmp_path / "q.yaml"
    questions.write_text(yaml.safe_dump(items), encoding="utf-8")
    calls = []

    def fake_run(question):
        calls.append(question)
        if question == "question 2":
            raise RuntimeError("LLM unreachable")
        if question == "question 3":
            return _state("   ", ["data-residency-policy.md"])
        return _state("residency", ["data-residency-policy.md"])

    md, csv_path = tmp_path / "r.md", tmp_path / "r.csv"
    code = run_eval.main(["--questions", str(questions), "--out", str(md), "--csv", str(csv_path)],
                         run_fn=fake_run)

    assert code == 0
    assert len(calls) == 5
    with csv_path.open(encoding="utf-8") as fh:
        rows = {r["id"]: r for r in csv.DictReader(fh)}
    assert float(rows["Q02"]["score"]) == 0.0
    assert "RuntimeError" in rows["Q02"]["error"] and "LLM unreachable" in rows["Q02"]["error"]
    assert float(rows["Q03"]["score"]) == 0.0
    assert "empty answer" in rows["Q03"]["error"]
    for qid in ("Q01", "Q04", "Q05"):
        assert float(rows[qid]["score"]) == 1.0 and rows[qid]["error"] == ""
    assert "Overall score: 0.60" in md.read_text(encoding="utf-8")


# ---------------------------------------------------------- committed results file
def test_committed_results_cover_every_question():
    items = yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))
    text = (ROOT / "eval" / "results.md").read_text(encoding="utf-8")
    assert "Overall score:" in text
    assert "LLM mode:" in text
    for item in items:
        assert f"| {item['id']} |" in text
