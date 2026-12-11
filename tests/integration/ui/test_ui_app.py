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

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from tests.support.helpers import DEMO_QUESTION, ROOT

APP = str(ROOT / "packages" / "ui" / "src" / "govassist" / "ui" / "app.py")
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


def _text(node) -> str:
    """Every markdown value under ``node``, joined in page order."""
    return "\n".join(m.value for m in node.markdown)


def _messages(at: AppTest, role: str):
    return [m for m in at.chat_message if m.name == role]


def _rows(status) -> list[str]:
    """The step-timeline rows (one markdown block each) rendered in the steps panel."""
    return [m.value for m in status.markdown]


def _step_name(row: str) -> str:
    return re.match(r"\*\*(.+?)\*\*", row).group(1)


def _source_lines(node) -> list[str]:
    """The sources list items: ``- <doc_type>: `<file>` (<section>)``."""
    return [line for line in _text(node).splitlines() if re.fullmatch(r"- [\w-]+: `[^`]+` \(.*\)", line)]


def _chat_input_proto(at: AppTest):
    return at.chat_input[0].proto


def _updates(answer: str):
    """A short scripted workflow run (stream_mode="updates" events)."""
    step = lambda name, detail: {"name": name, "detail": detail, "status": "done", "duration": 0.1}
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
def test_welcome_state_shows_title_and_an_enabled_input():
    at = _app()

    assert at.title[0].value == "GovAssist"
    assert "Ask across ADRs, runbooks and policies" in at.caption[0].value
    assert not at.chat_message
    proto = _chat_input_proto(at)
    assert proto.placeholder == INPUT_PLACEHOLDER
    assert not proto.disabled


def test_sidebar_has_four_examples_demo_first():
    at = _app()

    assert at.sidebar.subheader[0].value == "Try an example"
    assert len(at.sidebar.button) == 4
    assert at.sidebar.button[0].label == DEMO_QUESTION


# ------------------------------------------------------------------------ LLM status
def test_llm_status_shows_the_local_model_name():
    at = _app()

    (status,) = at.sidebar.success
    assert "LLM: local" in status.value
    assert "llama3.2:3b" in status.value
    assert not at.sidebar.error


def test_llm_status_shows_why_the_local_model_is_unavailable(monkeypatch):
    from govassist.api import llm

    def unavailable(model, base_url):
        raise llm.LLMUnavailableError("Ollama is unreachable at http://localhost:11434 (refused).")

    monkeypatch.setattr(llm, "_connect", unavailable)
    at = _app()

    (error,) = at.sidebar.error
    assert "LLM: unavailable" in error.value
    assert "Ollama is unreachable at http://localhost:11434 (refused)." in error.value
    assert "Questions cannot be answered until the local model is ready." in error.value
    assert not at.sidebar.success


# ------------------------------------------------------------------- demo conversation
def test_demo_example_button_submits_the_demo_question(workflow_module):
    at = _app()
    at.sidebar.button[0].click().run()
    assert not at.exception, at.exception

    users = _messages(at, "user")
    assert len(users) == 1 and DEMO_QUESTION in _text(users[0])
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

    names = [_step_name(r) for r in rows]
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
        assert "- Retrieve: query=" in rows[i] and "- Grade: " in rows[i]
    assert "Completeness check" in names
    assert names[-4:] == ["Compliance check", "Collect rule evidence", "Synthesize answer", "Verify answer"]
    assert names.index("Compliance check") > max(i for i, n in enumerate(names) if n == "Completeness check")
    assert "Searching again" not in names

    # AC-2: answer, then the compliance check (FAIL, cited rules), then the sources
    text = _text(assistant)
    first_line = expected["answer"].splitlines()[0]
    assert first_line in text
    assert "Compliance check: FAIL" in text
    assert text.index("Compliance check: FAIL") > text.index(first_line)
    for param in ("data_type: customer_pii", "hosting_region: us-east", "model_type: third_party_api"):
        assert param in text

    (table,) = assistant.dataframe
    df = table.value
    assert list(df.columns) == ["Rule", "Result", "Explanation", "Source"]
    by_rule = dict(zip(df["Rule"], df["Result"], strict=True))
    assert by_rule["DR-01"] == "Fail" and by_rule["AI-03"] == "Fail"
    assert set(df["Result"]) <= {"Pass", "Fail"}
    assert "data-residency-policy.md" in set(df["Source"])

    n = len(expected["sources"])
    assert assistant.subheader[0].value == f"Sources ({n})"
    sources = _source_lines(assistant)
    assert len(sources) == n
    for source in expected["sources"]:
        assert source["source"] in text
    assert text.index(sources[0]) > text.index("Compliance check: FAIL")

    # the input is usable again
    proto = _chat_input_proto(at)
    assert not proto.disabled and proto.placeholder == INPUT_PLACEHOLDER


def test_step_rows_carry_a_status_word(workflow_module):
    at = _ask(_app(), DEMO_QUESTION)
    rows = _rows(_messages(at, "assistant")[0].status[0])
    assert rows
    for row in rows:
        assert re.search(r" · (Done|Retry|Failed|Skipped) · ", row)


# -------------------------------------------------------------------- other run states
def test_single_topic_question_has_no_compliance_check(workflow_module):
    at = _ask(_app(), SINGLE_TOPIC)
    (assistant,) = _messages(at, "assistant")

    rows = _rows(assistant.status[0])
    assert any("Compliance check skipped" in r and "parameters not determinable" in r for r in rows)
    assert sum("Research sub-task" in r for r in rows) == 1
    assert not any("Searching again" in r for r in rows)

    text = _text(assistant)
    assert "Compliance check:" not in text
    assert not assistant.dataframe
    assert "data-residency-policy.md" in text


def test_no_sources_question_shows_retry_and_failed_rows_and_could_not_answer(workflow_module):
    at = _ask(_app(), OFF_TOPIC)
    (assistant,) = _messages(at, "assistant")

    rows = _rows(assistant.status[0])
    assert any("Searching again" in r and " · Retry · " in r for r in rows)
    assert any(" · Failed · " in r for r in rows)

    assert "Could not answer" in _text(assistant)
    assert assistant.subheader[0].value == "Sources (0)"
    assert not _source_lines(assistant)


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
        raise workflow_module.NodeFailedError("extract_compliance_params", RuntimeError("LLM unreachable"))

    monkeypatch.setattr(workflow_module, "stream", failing)
    at = _ask(_app(), "first question")

    (assistant,) = _messages(at, "assistant")
    (error,) = assistant.error
    assert "Something went wrong while answering" in error.value
    assert "Check that Ollama is running and the model is pulled, then try again." in error.value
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
    assert len(users) == 2 and "first question" in _text(users[0])
    assert assistants[0].error  # the earlier turn stays intact
    assert not assistants[1].error
    assert "data-residency-policy.md" in _text(assistants[1])


def test_empty_answer_shows_the_no_answer_error(monkeypatch, workflow_module):
    monkeypatch.setattr(workflow_module, "stream", lambda question: _updates("   "))
    at = _ask(_app(), "anything")

    (assistant,) = _messages(at, "assistant")
    (error,) = assistant.error
    assert "No answer was produced for this question." in error.value
    assert not _chat_input_proto(at).disabled


# -------------------------------------------------------------------- backend unreachable
def test_unreachable_backend_shows_an_api_error_and_an_error_turn(monkeypatch):
    import httpx

    from govassist.ui import client

    def refused(request):
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr(
        client, "get_client", lambda: httpx.Client(base_url="http://api.test", transport=httpx.MockTransport(refused))
    )
    at = _app()
    (unknown,) = at.sidebar.error
    assert "LLM: unknown" in unknown.value and "Backend unreachable" in unknown.value

    _ask(at, SINGLE_TOPIC)
    (assistant,) = _messages(at, "assistant")
    (error,) = assistant.error
    assert "cannot reach the API" in error.value
    assert "Check that the API is running" in error.value
    (status,) = assistant.status
    assert status.label == "Stopped at: API" and status.state == "error"
    assert not _chat_input_proto(at).disabled
