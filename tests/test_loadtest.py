"""USR-003-02: the load test's statistics, CLI checks, failure handling and report.

``workflow.run`` is replaced by fakes (QA strategy: test the maths and the timeout with
a fake, not with real threads over the real workflow).
"""

import json
import re
import threading
import time
from pathlib import Path

import pytest
import yaml

from loadtest import run as loadtest
from loadtest import stats

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = [i["question"] for i in yaml.safe_load((ROOT / "eval" / "questions.yaml").read_text("utf-8"))]
TIMINGS = {"decompose": 1.0, "retrieval": 0.2, "llm.answer": 6.0, "synthesize_answer": 1.0}


def _ok(question):
    return {"answer": "ok", "timings": dict(TIMINGS)}


# -------------------------------------------------------------------- statistics
def test_percentiles_on_a_known_list():
    values = list(range(1, 101))
    assert stats.percentile(values, 50) == 50
    assert stats.percentile(values, 95) == 95
    assert stats.percentile(values, 100) == 100
    assert stats.percentile([3.0], 95) == 3.0
    assert stats.percentile(list(reversed(values)), 50) == 50  # order does not matter


def test_percentile_of_nothing_is_none():
    assert stats.percentile([], 50) is None
    summary = stats.latency_summary([])
    assert summary == {"p50": None, "p95": None, "p99": None, "max": None, "mean": None}


def test_latency_summary_and_throughput():
    summary = stats.latency_summary([0.1 * i for i in range(1, 11)])
    assert summary["p50"] == pytest.approx(0.5)
    assert summary["p95"] == pytest.approx(1.0)
    assert summary["max"] == pytest.approx(1.0)
    assert summary["mean"] == pytest.approx(0.55)
    assert stats.throughput(42, 21.0) == pytest.approx(2.0)
    assert stats.throughput(5, 0.0) == 0.0


def test_stage_breakdown_maps_workflow_timings_to_the_four_stages():
    timings = {
        "decompose": 1.0,
        "retrieval": 0.2,
        "llm.decompose": 0.5,
        "llm.answer": 6.0,
        "llm.grade": 0.5,
        "synthesize_answer": 1.0,
        "research_subtask": 0.4,
    }
    assert stats.stage_breakdown(timings) == {
        "decomposition": 1.0,
        "retrieval": 0.2,
        "llm_calls": 7.0,
        "synthesis": 1.0,
    }


def test_stage_averages_and_bottleneck():
    runs = [TIMINGS, {"decompose": 3.0, "retrieval": 0.4, "llm.answer": 8.0, "synthesize_answer": 1.0}]
    averages = stats.stage_averages(runs)
    assert averages == pytest.approx({"decomposition": 2.0, "retrieval": 0.3, "llm_calls": 7.0, "synthesis": 1.0})
    assert stats.bottleneck(averages) == "llm_calls"
    assert stats.bottleneck({}) is None


# ---------------------------------------------------------- CLI range validation
@pytest.mark.parametrize("argv", [["--queries", "49"], ["--queries", "201"], ["--queries", "abc"]])
def test_query_count_out_of_range_is_rejected(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        loadtest.parse_args(argv)
    assert exc.value.code == 2
    assert "between 50 and 200" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "5"])
def test_concurrency_out_of_range_is_rejected(value, capsys):
    with pytest.raises(SystemExit):
        loadtest.parse_args(["--concurrency", value])
    assert "between 1 and 4" in capsys.readouterr().err


def test_defaults():
    args = loadtest.parse_args([])
    assert args.queries == 100
    assert args.concurrency == 2
    assert args.timeout > 0


def test_sampling_draws_with_replacement_from_the_questions():
    sample = loadtest.sample_queries(["a", "b", "c"], 50, seed=1)
    assert len(sample) == 50 and set(sample) <= {"a", "b", "c"}
    assert sample == loadtest.sample_queries(["a", "b", "c"], 50, seed=1)


# ------------------------------------------------------- AC-1: latency metrics
def test_main_sends_the_requested_queries_and_reports_the_metrics(tmp_path, capsys):
    calls = []
    lock = threading.Lock()

    def fake_run(question):
        with lock:
            calls.append(question)
        time.sleep(0.01)
        return _ok(question)

    md, js = tmp_path / "report.md", tmp_path / "report.json"
    code = loadtest.main(
        ["--queries", "50", "--concurrency", "2", "--out", str(md), "--json", str(js)], run_fn=fake_run
    )

    assert code == 0
    assert len(calls) == 50 and set(calls) <= set(QUESTIONS)
    report = json.loads(js.read_text(encoding="utf-8"))
    assert report["queries"] == 50 and report["concurrency"] == 2
    assert report["successes"] == 50 and report["errors"] == 0
    assert report["total_duration_s"] > 0 and report["throughput_qps"] > 0
    for key in ("p50", "p95", "max"):
        assert report["latency_s"][key] >= 0.01
    text = md.read_text(encoding="utf-8")
    for label in ("Total duration", "Successes", "Errors", "Throughput", "p50", "p95", "Max"):
        assert label in text
    out = capsys.readouterr().out
    assert "p95" in out and "Bottleneck" in out


# ------------------------------------------- AC-2: stage averages and bottleneck
def test_report_shows_stage_averages_and_names_the_bottleneck(tmp_path):
    md, js = tmp_path / "report.md", tmp_path / "report.json"
    loadtest.main(["--queries", "50", "--concurrency", "4", "--out", str(md), "--json", str(js)], run_fn=_ok)

    report = json.loads(js.read_text(encoding="utf-8"))
    assert report["stage_averages_s"] == pytest.approx(
        {"decomposition": 1.0, "retrieval": 0.2, "llm_calls": 6.0, "synthesis": 1.0}
    )
    assert report["bottleneck"] == "llm_calls"
    text = md.read_text(encoding="utf-8")
    for stage in ("Decomposition", "Retrieval", "LLM calls", "Synthesis"):
        assert stage in text
    assert re.search(r"Main bottleneck: \*\*LLM calls\*\*", text)


def test_hand_written_suggestions_survive_a_rerun(tmp_path):
    md, js = tmp_path / "report.md", tmp_path / "report.json"
    argv = ["--queries", "50", "--out", str(md), "--json", str(js)]
    loadtest.main(argv, run_fn=_ok)
    first = md.read_text(encoding="utf-8")
    assert loadtest.SUGGESTIONS_START in first and loadtest.SUGGESTIONS_END in first

    mine = "- Use a smaller quantised model.\n- Cache embeddings of repeated sub-tasks."
    start = first.index(loadtest.SUGGESTIONS_START) + len(loadtest.SUGGESTIONS_START)
    end = first.index(loadtest.SUGGESTIONS_END)
    md.write_text(first[:start] + "\n" + mine + "\n" + first[end:], encoding="utf-8")

    loadtest.main(argv, run_fn=_ok)
    assert mine in md.read_text(encoding="utf-8")


# ------------------------------------- AC-3: failures counted, stats from successes
def test_failures_and_timeouts_are_counted_and_excluded_from_latency(tmp_path):
    counter = {"n": 0}
    lock = threading.Lock()
    raising, slow = {3, 10, 20, 30, 40}, {5, 15, 25}

    def fake_run(question):
        with lock:
            counter["n"] += 1
            n = counter["n"]
        if n in raising:
            raise ValueError("bad output")
        if n in slow:
            time.sleep(0.6)
            return _ok(question)
        time.sleep(0.01)
        return _ok(question)

    started = time.perf_counter()
    result = loadtest.run_load_test(
        loadtest.sample_queries(QUESTIONS, 50, seed=0), fake_run, concurrency=2, timeout=0.2
    )
    assert time.perf_counter() - started < 10  # the run always terminates

    assert counter["n"] == 50
    assert result["successes"] == 42
    assert result["errors"] == 8
    assert result["error_types"] == {"ValueError": 5, "TimeoutError": 3}
    assert len(result["failures"]) == 8
    assert {f["error_type"] for f in result["failures"]} == {"ValueError", "TimeoutError"}
    assert all(f["question"] in QUESTIONS for f in result["failures"])
    assert len(result["latencies"]) == 42
    assert result["latency_s"]["max"] < 0.2  # the slow and failed queries are excluded


def test_failures_are_listed_in_the_report(tmp_path):
    def fake_run(question):
        raise KeyError("answer")

    md, js = tmp_path / "report.md", tmp_path / "report.json"
    code = loadtest.main(["--queries", "50", "--out", str(md), "--json", str(js)], run_fn=fake_run)
    assert code == 0
    report = json.loads(js.read_text(encoding="utf-8"))
    assert report["successes"] == 0 and report["errors"] == 50
    assert report["error_types"] == {"KeyError": 50}
    assert report["latency_s"]["p50"] is None and report["bottleneck"] is None
    assert "KeyError" in md.read_text(encoding="utf-8")


# ------------------------------------------------------------ committed report
def test_committed_report_names_a_bottleneck_and_one_or_two_suggestions():
    text = (ROOT / "loadtest" / "report.md").read_text(encoding="utf-8")
    assert re.search(r"Main bottleneck: \*\*(Decomposition|Retrieval|LLM calls|Synthesis)\*\*", text)
    assert "LLM model:" in text
    start = text.index(loadtest.SUGGESTIONS_START) + len(loadtest.SUGGESTIONS_START)
    block = text[start : text.index(loadtest.SUGGESTIONS_END)]
    suggestions = [line for line in block.splitlines() if re.match(r"\s*(?:[-*]|\d+\.)\s+\S", line)]
    assert 1 <= len(suggestions) <= 2
    report = json.loads((ROOT / "loadtest" / "report.json").read_text(encoding="utf-8"))
    assert 50 <= report["queries"] <= 200 and report["bottleneck"]


# ------------------------------------------- cold start: warm-up before timing
def test_real_workflow_run_is_warmed_up_before_timing(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(loadtest, "_warm_up", lambda: calls.append("warm") or 3.5)
    monkeypatch.setattr(loadtest, "_workflow_run", lambda q: calls.append("query") or _ok(q))
    md, js = tmp_path / "report.md", tmp_path / "report.json"
    loadtest.main(["--queries", "50", "--concurrency", "2", "--out", str(md), "--json", str(js)])

    assert calls[0] == "warm" and calls.count("warm") == 1 and calls.count("query") == 50
    assert json.loads(js.read_text(encoding="utf-8"))["warmup_s"] == 3.5
    assert "Warm-up" in md.read_text(encoding="utf-8") and "3.50 s" in md.read_text(encoding="utf-8")


def test_injected_run_fn_is_not_warmed_up(tmp_path, monkeypatch):
    monkeypatch.setattr(loadtest, "_warm_up", lambda: pytest.fail("warm-up must not run for a fake"))
    md, js = tmp_path / "report.md", tmp_path / "report.json"
    loadtest.main(["--queries", "50", "--out", str(md), "--json", str(js)], run_fn=_ok)
    assert "Warm-up" not in md.read_text(encoding="utf-8")


# ------------------------------------------- LLM calls by kind (bottleneck depth)
def test_llm_breakdown_averages_calls_and_seconds_per_kind():
    timings = [{"llm.grade": 4.0, "llm.answer": 6.0, "retrieval": 0.1}, {"llm.grade": 2.0, "llm.answer": 8.0}]
    counts = [{"llm.grade": 8, "llm.answer": 1, "retrieval": 2}, {"llm.grade": 4, "llm.answer": 1}]
    out = stats.llm_breakdown(timings, counts)
    assert list(out) == ["answer", "grade"]  # most time first
    assert out["answer"] == pytest.approx({"calls_per_query": 1.0, "seconds_per_query": 7.0, "seconds_per_call": 7.0})
    assert out["grade"] == pytest.approx({"calls_per_query": 6.0, "seconds_per_query": 3.0, "seconds_per_call": 0.5})
    assert stats.llm_breakdown([], []) == {}


def test_report_lists_llm_calls_by_kind_and_subtasks_per_query(tmp_path):
    def run(question):
        return {
            "answer": "ok",
            "subtasks": ["a", "b"],
            "timings": dict(TIMINGS),
            "call_counts": {"llm.answer": 1, "retrieval": 3},
        }

    md, js = tmp_path / "report.md", tmp_path / "report.json"
    loadtest.main(["--queries", "50", "--out", str(md), "--json", str(js)], run_fn=run)
    text = md.read_text(encoding="utf-8")
    assert "## LLM calls by kind" in text
    assert "| answer | 1.0 | 6.000 s | 6.000 s |" in text
    assert "Sub-tasks per query: 2.00; searches per query: 3.00." in text
    assert "| p99 latency |" in text
    assert json.loads(js.read_text(encoding="utf-8"))["llm_by_kind"]["answer"]["calls_per_query"] == 1.0
