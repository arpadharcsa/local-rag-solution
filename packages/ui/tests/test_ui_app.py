"""Streamlit chat page ``EPIC-002-ChatPage`` (USR-002-03), driven headless with ``AppTest``.

Covers USR-002-03/AC-1 (steps visible while the agent works), AC-2 (sources and the
compliance result accompany the answer) and AC-3 (errors are shown, not fatal), plus the
UI spec's states: welcome, running, complete, no-compliance, no-sources, dummy-mode,
error, empty-answer and backend-unreachable. Every test runs on the dummy LLM. The page
talks to the real API served in-process (``conftest.py``); the workflow behind it is the
real one over the sample index unless a test replaces ``workflow.stream``.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from tests.helpers import DEMO_QUESTION

APP = str(Path(__file__).resolve().parent.parent / "src" / "govassist" / "ui" / "app.py")
TIMEOUT = 120
INPUT_PLACEHOLDER = "Ask about ADRs, runbooks, security or AI policies…"
SINGLE_TOPIC = "Which region may we host customer data in?"
OFF_TOPIC = "recipe for sourdough bread"


# ----------------------------------------------------------------------------- helpers
def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, at.exception
    return at


def _ask(at: AppTest, question: str) -> AppTest:
    at.chat_input[0].set_value(question).run()
    assert not at.exception, at.exception
    return at


def _html(node) -> str:
    """Every markdown value under ``node`` (unsafe HTML included), joined."""
    return "\n".join(m.value for m in node.markdown)


def _messages(at: AppTest, role: str):
    return [m for m in at.chat_message if m.name == role]


def _rows(node) -> list[str]:
    """The step-timeline rows (one ``ga-step`` block each) rendered under ``node``."""
    return [m.value for m in node.markdown if 'class="ga-step ' in m.value]


def _chips(node) -> int:
    """Source chips (the outer ``ga-chip`` span, not its ``ga-chip__*`` parts)."""
    return len(re.findall(r'class="ga-chip[ "]', _html(node)))


def _chat_input_proto(at: AppTest):
    return at.chat_input[0].proto


def _updates(answer: str):
    """A short scripted workflow run (stream_mode="updates" events)."""
    step = lambda name, detail: {"name": name, "detail": detail, "status": "done", "duration": 0.1}  # noqa: E731
    yield {"decompose": {"subtasks": ["q"], "steps": [step("decompose", "1 sub-task")], "timings": {}}}
    yield {
        "extract_compliance_params": {
            "compliance_params": {},
            "steps": [
                {
                    "name": "extract_compliance_params",
                    "detail": "parameters not determinable from the question: compliance check skipped",
                    "status": "skipped",
                    "duration": 0.1,
                }
            ],
            "timings": {},
        }
    }
    yield {"synthesize_answer": {"answer": answer, "sources": [], "steps": [step("synthesize_answer", "x")]}}


@pytest.fixture
def workflow_module(index_env):
    from govassist.api import workflow

    return workflow


# ------------------------------------------------------------------------------ welcome
def test_welcome_state_shows_hero_examples_and_an_enabled_input():
    at = _app()

    main = _html(at.main)
    assert "Ask across ADRs, runbooks and policies" in main
    assert "Every answer shows the agent's steps, its sources and a compliance verdict" in main
    for pill in ("6-node workflow", "RAG subgraph", "Deterministic compliance tool"):
        assert pill in main
    assert not at.chat_message

    # three welcome example cards mirror sidebar examples 1-3
    sidebar_labels = [b.label for b in at.sidebar.button]
    card_labels = [b.label for b in at.main.button if b.label in sidebar_labels]
    assert card_labels == sidebar_labels[:3]

    proto = _chat_input_proto(at)
    assert proto.placeholder == INPUT_PLACEHOLDER
    assert not proto.disabled


def test_sidebar_has_brand_mode_card_and_four_examples_demo_first():
    at = _app()

    side = _html(at.sidebar)
    assert "GovAssist" in side
    assert "Engineering &amp; AI governance, answered with receipts" in side or (
        "Engineering & AI governance, answered with receipts" in side
    )
    assert "Try an example" in side
    assert len(at.sidebar.button) == 4
    assert at.sidebar.button[0].label == DEMO_QUESTION
    assert ">Demo<" in side  # the "Demo" pill marks the first example


# --------------------------------------------------------------------------- LLM modes
def test_dummy_mode_card_and_dismissible_banner():
    at = _app()

    side = _html(at.sidebar)
    assert "LLM: dummy fallback" in side
    assert "Local model unavailable. Answers are canned and deterministic. See README › LLM modes." in side

    banner = "Running on the dummy LLM. Answers are canned."
    assert banner in _html(at.main)

    dismiss = [b for b in at.main.button if b.label == "Dismiss"]
    assert dismiss
    dismiss[0].click().run()
    assert banner not in _html(at.main)
    at.run()
    assert banner not in _html(at.main)  # one-time: stays dismissed for the session


def test_local_mode_card_shows_model_name(monkeypatch):
    from govassist.api import llm

    class FakeOllama:
        mode = "ollama"
        model = "llama3.2:3b"

    monkeypatch.setattr(llm, "get_llm", lambda: FakeOllama())
    at = _app()

    side = _html(at.sidebar)
    assert "LLM: local" in side
    assert "llama3.2:3b" in side
    assert "dummy fallback" not in side
    assert "Running on the dummy LLM" not in _html(at.main)


# ------------------------------------------------------------------- demo conversation
def test_demo_example_button_submits_the_demo_question(workflow_module):
    at = _app()
    at.sidebar.button[0].click().run()
    assert not at.exception, at.exception

    users = _messages(at, "user")
    assert len(users) == 1 and DEMO_QUESTION in _html(users[0])
    assert len(_messages(at, "assistant")) == 1


def test_demo_conversation_shows_steps_answer_compliance_and_sources(workflow_module):
    expected = workflow_module.run(DEMO_QUESTION)
    at = _ask(_app(), DEMO_QUESTION)

    (assistant,) = _messages(at, "assistant")

    # AC-1: the steps panel, collapsed on completion to "N steps · X s"
    (status,) = assistant.status
    rows = _rows(status)
    assert re.fullmatch(rf"{len(rows)} steps · \d+\.\d s", status.label)
    assert status.state == "complete"
    assert not status.proto.expanded

    names = [re.search(r'class="ga-step__name">([^<]+)<', r).group(1) for r in rows]
    assert names[0] == "Decompose"
    assert "split into 3 sub-tasks" in rows[0]
    assert names[1] == "Extract compliance parameters"
    assert "customer_pii" in rows[1]
    # the sub-tasks are researched in parallel: rows appear as each one finishes
    assert sorted(n for n in names if n.startswith("Research sub-task")) == [
        "Research sub-task 1",
        "Research sub-task 2",
        "Research sub-task 3",
    ]
    research = [i for i, n in enumerate(names) if n.startswith("Research sub-task")]
    assert max(research) < names.index("Completeness check")  # all branches finish before the join
    for i in research:  # the RAG subgraph's own steps, nested under each research row
        assert "↳ Retrieve: query=" in rows[i] and "↳ Grade: " in rows[i]
    assert "Completeness check" in names
    assert names[-4:] == ["Compliance check", "Collect rule evidence", "Synthesize answer", "Verify answer"]
    assert names.index("Compliance check") > max(i for i, n in enumerate(names) if n == "Completeness check")
    assert "Searching again" not in names

    # AC-2: answer, then the compliance card (FAIL badge, cited rules), then the sources
    html = _html(assistant)
    assert expected["answer"].splitlines()[0] in html
    assert 'ga-badge ga-badge--fail' in html and "FAIL" in html
    assert html.index("ga-badge--fail") > html.index(expected["answer"].splitlines()[0])
    for chip in ("data_type: customer_pii", "hosting_region: us-east", "model_type: third_party_api"):
        assert chip in html

    (table,) = assistant.dataframe
    df = table.value
    assert list(df.columns) == ["Rule", "Result", "Explanation", "Source"]
    by_rule = dict(zip(df["Rule"], df["Result"], strict=True))
    assert by_rule["DR-01"] == "✕ Fail" and by_rule["AI-03"] == "✕ Fail"
    assert set(df["Result"]) <= {"✓ Pass", "✕ Fail"}  # icon plus text, never colour alone
    assert "data-residency-policy.md" in set(df["Source"])

    n = len(expected["sources"])
    assert f"Sources ({n})" in html
    assert _chips(assistant) == n
    for source in expected["sources"]:
        assert source["source"] in html
    assert html.index("Sources (") > html.index("ga-badge--fail")

    # the input is usable again
    proto = _chat_input_proto(at)
    assert not proto.disabled and proto.placeholder == INPUT_PLACEHOLDER


def test_step_rows_carry_an_icon_and_a_status_word(workflow_module):
    at = _ask(_app(), DEMO_QUESTION)
    rows = _rows(_messages(at, "assistant")[0].status[0])
    assert rows
    for row in rows:
        assert 'class="ga-icon"' in row
        assert re.search(r"\b(Done|Retry|Failed|Skipped)\b", row)


# -------------------------------------------------------------------- other run states
def test_single_topic_question_has_no_compliance_card(workflow_module):
    at = _ask(_app(), SINGLE_TOPIC)
    (assistant,) = _messages(at, "assistant")

    rows = _rows(assistant.status[0])
    assert any("Compliance check skipped" in r and "parameters not determinable" in r for r in rows)
    assert sum("Research sub-task" in r for r in rows) == 1
    assert not any("Searching again" in r for r in rows)

    html = _html(assistant)
    assert "ga-badge" not in html
    assert not assistant.dataframe
    assert "data-residency-policy.md" in html


def test_no_sources_question_shows_retry_danger_row_and_could_not_answer(workflow_module):
    at = _ask(_app(), OFF_TOPIC)
    (assistant,) = _messages(at, "assistant")

    rows = _rows(assistant.status[0])
    assert any("ga-step--retry" in r and "Searching again" in r for r in rows)
    assert any("ga-step--failed" in r for r in rows)

    html = _html(assistant)
    assert "ga-callout--warning" in html and "Could not answer" in html
    assert "Sources (0)" in html
    assert _chips(assistant) == 0


def test_running_state_disables_input_and_streams_steps(monkeypatch):
    from govassist.ui import client

    def stream(question):
        events = _updates("never reached")
        yield next(events)
        st.stop()  # freeze the page mid-run, as the user sees it while the agent works

    monkeypatch.setattr(client, "stream", stream)  # page side: st.stop() must run in the page
    at = _ask(_app(), SINGLE_TOPIC)

    proto = _chat_input_proto(at)
    assert proto.disabled
    assert proto.placeholder == "Agent is working…"

    (assistant,) = _messages(at, "assistant")
    (status,) = assistant.status
    assert status.label == "Agent steps · Working…"
    assert status.state == "running"
    assert status.proto.expanded
    assert any("Decompose" in r for r in _rows(status))


# ----------------------------------------------------------------------------- errors
def test_workflow_error_is_shown_and_the_page_stays_usable(monkeypatch, workflow_module):
    real_stream = workflow_module.stream

    def failing(question):
        events = _updates("x")
        yield next(events)
        raise RuntimeError("LLM unreachable")

    monkeypatch.setattr(workflow_module, "stream", failing)
    at = _ask(_app(), "first question")

    (assistant,) = _messages(at, "assistant")
    (error,) = assistant.error
    assert "Something went wrong while answering" in error.value
    assert "Check that Ollama is running, or switch to dummy mode, then try again." in error.value
    assert "LLM unreachable" in error.value
    assert "Traceback" not in error.value
    (status,) = assistant.status
    assert status.label == "Stopped at: extract_compliance_params"
    assert status.state == "error"
    assert not _chat_input_proto(at).disabled

    monkeypatch.setattr(workflow_module, "stream", real_stream)
    _ask(at, SINGLE_TOPIC)

    users = _messages(at, "user")
    assistants = _messages(at, "assistant")
    assert len(users) == 2 and "first question" in _html(users[0])
    assert assistants[0].error  # the earlier turn stays intact
    assert not assistants[1].error
    assert "data-residency-policy.md" in _html(assistants[1])


def test_empty_answer_shows_the_no_answer_error_card(monkeypatch, workflow_module):
    monkeypatch.setattr(workflow_module, "stream", lambda question: _updates("   "))
    at = _ask(_app(), "anything")

    (assistant,) = _messages(at, "assistant")
    (error,) = assistant.error
    assert "No answer was produced for this question." in error.value
    assert not _chat_input_proto(at).disabled


# ------------------------------------------------------------------------ no font fetch
def test_page_makes_no_runtime_network_fetch(workflow_module):
    at = _ask(_app(), DEMO_QUESTION)
    everything = _html(at.main) + _html(at.sidebar)
    assert "@import" not in everything
    assert "fonts.googleapis" not in everything
    assert not re.search(r"(src|href)=[\"']https?://", everything)
    assert not re.search(r"url\(\s*[\"']?https?://", everything)


# -------------------------------------------------------------------- backend unreachable
def test_unreachable_backend_shows_an_api_card_and_an_error_turn(monkeypatch):
    import httpx

    from govassist.ui import client

    def refused(request):
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr(client, "get_client", lambda: httpx.Client(base_url="http://api.test",
                                                                  transport=httpx.MockTransport(refused)))
    at = _app()
    side = _html(at.sidebar)
    assert "LLM: unknown" in side and "Backend unreachable" in side
    assert "Running on the dummy LLM" not in _html(at.main)

    _ask(at, SINGLE_TOPIC)
    (assistant,) = _messages(at, "assistant")
    (error,) = assistant.error
    assert "cannot reach the API" in error.value
    assert "Check that the API is running" in error.value
    (status,) = assistant.status
    assert status.label == "Stopped at: API" and status.state == "error"
    assert not _chat_input_proto(at).disabled
