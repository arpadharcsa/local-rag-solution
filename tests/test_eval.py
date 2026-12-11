"""USR-003-01: the evaluation set, its scoring and the evaluation script.

``workflow.run`` is replaced by fakes (QA strategy: no real workflow needed for the
script's own logic); the question file is the committed ``eval/questions.yaml``.
"""

import csv
import json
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
        "sources": [{"source": f, "section": "S", "doc_type": "policy", "label": f"{f} – S"} for f in files],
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
    assert {i["category"] for i in items} == {"single-topic", "multi-topic", "compliance", "out-of-scope"}
    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids))
    for item in items:
        assert item["question"].strip()
        assert item["category"].strip()
        if item["category"] == "out-of-scope":
            assert not item.get("expected_sources"), item["id"]
            continue
        assert item["expected_keywords"] and all(k.strip() for k in item["expected_keywords"])
        assert item["expected_sources"], item["id"]
        for source in item["expected_sources"]:
            assert source in KB_FILES, f"{item['id']}: {source} is not a file under data/kb"
    assert run_eval.load_questions(QUESTIONS) == items


def test_expected_verdicts_are_what_the_compliance_tool_returns():
    """The expected verdicts are not hand-guessed: the deterministic tool agrees with them."""
    from govassist.api.compliance.tool import check_compliance
    from tests.dummy_llm import DummyLLM

    compliance = [i for i in yaml.safe_load(QUESTIONS.read_text(encoding="utf-8")) if i["category"] == "compliance"]
    assert len(compliance) >= 3 and {i["expected_verdict"] for i in compliance} == {"pass", "fail"}
    for item in compliance:
        params = json.loads(DummyLLM()._extract_params(item["question"]))
        status, failed = scoring.actual_verdict(check_compliance(**params))
        assert status == item["expected_verdict"], item["id"]
        assert set(failed) == set(item["expected_failed_rules"]), item["id"]


def test_load_questions_rejects_an_item_without_sources(tmp_path):
    bad = tmp_path / "q.yaml"
    bad.write_text(
        yaml.safe_dump(
            [
                {
                    "id": "Q1",
                    "question": "q",
                    "category": "single-topic",
                    "expected_keywords": ["a"],
                    "expected_sources": [],
                }
            ]
        ),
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
    questions.write_text(yaml.safe_dump([_item(1), _item(2, keywords=("residency", "absent"))]), encoding="utf-8")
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
    assert "LLM model: dummy" in text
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

    run_eval.main(["--questions", str(questions), "--out", str(md), "--csv", str(csv_path), "--judge"], run_fn=run)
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
    code = run_eval.main(["--questions", str(questions), "--out", str(md), "--csv", str(csv_path)], run_fn=fake_run)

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
    assert "LLM model:" in text
    for item in items:
        assert f"| {item['id']} |" in text


# ------------------------------------------- compliance verdict, abstention, retrieval
def _compliance(status, failed=()):
    rules = [{"rule_id": r, "passed": False, "explanation": "", "source": "x.md"} for r in failed]
    rules.append({"rule_id": "OK-1", "passed": True, "explanation": "", "source": "x.md"})
    return {"status": status, "results": rules}


def test_actual_verdict_reads_status_failed_rules_skipped_and_error():
    assert scoring.actual_verdict(_compliance("fail", ["DR-01", "AI-04"])) == ("fail", ["DR-01", "AI-04"])
    assert scoring.actual_verdict({}) == ("skipped", [])
    assert scoring.actual_verdict(None) == ("skipped", [])
    assert scoring.actual_verdict({"error": "invalid_parameter"}) == ("error", [])


def test_verdict_is_correct_only_when_status_and_failed_rules_match():
    result = _compliance("fail", ["DR-01", "AI-04"])
    assert scoring.verdict_correct(result, "fail", ["AI-04", "DR-01"])  # order ignored
    assert not scoring.verdict_correct(result, "fail", ["DR-01"])  # a rule too many
    assert not scoring.verdict_correct(result, "pass", [])
    assert scoring.verdict_correct(result, "fail")  # rules not given: status only
    assert not scoring.verdict_correct({}, "fail", ["DR-01"])  # check skipped


def test_abstention_needs_no_citations_and_an_explicit_statement():
    assert scoring.abstained("No relevant sources were found, so this question could not be answered.", [])
    assert scoring.abstained("Could not answer: the sub-task (no relevant sources found)", [])
    assert not scoring.abstained("Could not answer: part two", ["a.md"])  # partial answer, cites a file
    assert not scoring.abstained("The leave policy is 12 weeks.", [])  # answered from nothing: no abstention
    assert scoring.out_of_scope_score("could not be answered", []) == 1.0
    assert scoring.out_of_scope_score("It is 12 weeks.", []) == 0.0


def test_retrieval_metrics_hit_recall_reciprocal_rank_and_precision():
    ranked = ["x.md", "a.md", "a.md", "y.md"]
    m = scoring.retrieval_metrics(ranked, ["a.md", "b.md"])
    assert m == {"hit": 1.0, "recall": 0.5, "rr": 0.5, "precision": 0.5}
    assert scoring.retrieval_metrics([], ["a.md"]) == {"hit": 0.0, "recall": 0.0, "rr": 0.0, "precision": 0.0}


def _compliance_item(i, verdict, failed):
    return {**_item(i), "category": "compliance", "expected_verdict": verdict, "expected_failed_rules": failed}


def _oos_item(i):
    return {
        "id": f"Q{i:02d}",
        "question": f"oos {i}",
        "category": "out-of-scope",
        "expected_keywords": [],
        "expected_sources": [],
    }


def test_evaluate_reports_verdict_accuracy_and_abstention():
    def fake_run(question):
        if question.startswith("oos"):
            answer = "No relevant sources were found, so this question could not be answered."
            return {**_state(answer, []), "compliance_result": {}}
        state = _state("The residency rule applies. DR-01", ["data-residency-policy.md"])
        return {**state, "compliance_result": _compliance("fail", ["DR-01"])}

    items = [_compliance_item(1, "fail", ["DR-01"]), _compliance_item(2, "pass", []), _oos_item(3), _item(4)]
    rows = run_eval.evaluate(items, fake_run)
    by_id = {r["id"]: r for r in rows}
    assert by_id["Q01"]["verdict"] == "fail" and by_id["Q01"]["verdict_ok"] == "yes"
    assert by_id["Q02"]["verdict_ok"] == "no"
    assert by_id["Q03"]["score"] == 1.0 and by_id["Q03"]["abstained"] == "yes"
    assert by_id["Q03"]["keyword_score"] is None  # not applicable, shown as "–"
    assert by_id["Q04"]["abstained"] == "no" and by_id["Q04"]["verdict"] == ""
    m = run_eval.summary_metrics(rows)
    assert m["verdict"] == (1, 2)
    assert m["oos_abstained"] == (1, 1)
    assert m["false_abstentions"] == (0, 3)
    text = run_eval.render_results(rows, "dummy")
    assert "| Compliance verdict correct (status and failed rules) | 1/2 |" in text
    assert "| Out-of-scope questions abstained | 1/1 |" in text
    assert "| Q03 | out-of-scope | – | – | 1.00 |" in text


def test_out_of_scope_answer_that_cites_sources_scores_zero():
    rows = run_eval.evaluate([_oos_item(1)], lambda q: _state("Leave is 12 weeks.", ["security-baseline-policy.md"]))
    assert rows[0]["score"] == 0.0 and rows[0]["abstained"] == "no"


def test_load_questions_validates_compliance_and_out_of_scope_items(tmp_path):
    path = tmp_path / "q.yaml"
    path.write_text(yaml.safe_dump([{**_compliance_item(1, "maybe", [])}]), encoding="utf-8")
    with pytest.raises(ValueError, match="expected_verdict"):
        run_eval.load_questions(path)
    path.write_text(yaml.safe_dump([{**_oos_item(1), "expected_sources": ["a.md"]}]), encoding="utf-8")
    with pytest.raises(ValueError, match="out-of-scope"):
        run_eval.load_questions(path)


def _doc(source):
    return {"text": "t", "metadata": {"source": source, "section": "S"}, "distance": 0.1}


def test_retrieval_evaluation_compares_search_rag_subgraph_and_workflow(tmp_path):
    items = [_item(1, sources=("a.md", "b.md")), _oos_item(2)]
    questions = tmp_path / "q.yaml"
    questions.write_text(yaml.safe_dump(items), encoding="utf-8")
    md, csv_path = tmp_path / "r.md", tmp_path / "r.csv"
    searched = []

    def search_fn(q):
        searched.append(q)
        return [_doc("x.md"), _doc("a.md"), _doc("a.md"), _doc("y.md")]

    run_eval.main(
        ["--questions", str(questions), "--out", str(md), "--csv", str(csv_path)],
        run_fn=lambda q: _state("residency", ["a.md", "b.md"]),
        search_fn=search_fn,
        rag_fn=lambda q: {"documents": [_doc("a.md")], "rewrites_used": 1},
    )

    assert searched == ["question 1"]  # out-of-scope questions are not retrieval-evaluated
    text = md.read_text(encoding="utf-8")
    assert "## Retrieval only (one node: the RAG subgraph)" in text
    # hit 1, recall 0.5, MRR 0.5 | rag recall 0.5, precision 1, empty 0, 1 rewrite | workflow recall 1
    assert "| single-topic | 1 | 1.00 | 0.50 | 0.50 | 0.50 | 1.00 | 0.00 | 1.00 | 1.00 |" in text


def test_retrieval_part_is_skipped_without_injected_retrievers_or_with_the_flag(tmp_path):
    questions = tmp_path / "q.yaml"
    questions.write_text(yaml.safe_dump([_item(1)]), encoding="utf-8")
    md, csv_path = tmp_path / "r.md", tmp_path / "r.csv"
    argv = ["--questions", str(questions), "--out", str(md), "--csv", str(csv_path)]
    run = lambda q: _state("residency", ["data-residency-policy.md"])
    run_eval.main(argv, run_fn=run)
    assert "Retrieval only" not in md.read_text(encoding="utf-8")
    run_eval.main(
        argv + ["--no-retrieval"],
        run_fn=run,
        search_fn=lambda q: pytest.fail("searched"),
        rag_fn=lambda q: pytest.fail("rag"),
    )
    assert "Retrieval only" not in md.read_text(encoding="utf-8")


def test_judge_prompt_carries_the_retrieved_chunks_and_the_dummy_checks_citations():
    state = {"results": {0: {"documents": [{"text": "EU only.", "metadata": {"source": "a.md", "section": "S"}}]}}}
    prompt = run_eval._judge_prompt("q?", "Per [a.md – S], EU only.", state)
    assert "- [a.md – S] EU only." in prompt and prompt.endswith("Answer: Per [a.md – S], EU only.")
    assert run_eval._judge("q?", "Per [a.md – S], EU only.", state) == "yes"
    assert run_eval._judge("q?", "Per b.md, anything goes.", state) == "no"  # cites a file it never retrieved


def test_load_questions_rejects_a_keyword_yaml_parsed_as_a_mapping(tmp_path):
    path = tmp_path / "q.yaml"
    path.write_text(
        "- {id: Q1, question: q, category: single-topic,\n"
        "   expected_keywords: [check: pass], expected_sources: [a.md]}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="quote"):
        run_eval.load_questions(path)
