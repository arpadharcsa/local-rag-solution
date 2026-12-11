"""Streamlit chat page ``EPIC-002-ChatPage`` (USR-002-03): ``streamlit run packages/ui/src/govassist/ui/app.py``.

One page: a sidebar (brand, LLM mode card, example questions) and a main column (hero
band, chat history, chat input). For each question the page consumes the backend's
``POST /ask/stream`` (:mod:`govassist.ui.client`, the same events as ``workflow.stream()``)
and shows, in one assistant message: the "Agent steps" panel
filled live, the answer, the compliance card and the sources row. Errors end the turn
with an error card; the page stays usable. History lives in ``st.session_state`` only.

A question is handled in its own script run: submitting stores it as ``pending`` and
reruns, so the chat input is shown disabled ("Agent is working…") while the agent works;
the finished turn is appended to the history and the page reruns with the input enabled.
"""
from __future__ import annotations

import logging
import time
from html import escape
from typing import Any, Literal

import pandas as pd
import streamlit as st

from govassist.ui import client as api
from govassist.ui.components import callout, source_chip, verdict_badge
from govassist.ui.theme import (
    BORDER,
    BRAND,
    RADIUS,
    SEMANTIC,
    SPACING,
    SURFACE,
    TEXT,
    inject_css,
)

logger = logging.getLogger(__name__)

DEMO_QUESTION = (
    "We plan to host a customer-data chatbot in a non-EU region using a third-party model: "
    "which ADRs, security policies and incident runbooks apply?"
)
EXAMPLES = [
    DEMO_QUESTION,
    "Which region may we host customer data in?",
    "Check compliance: public data, eu-west, self-hosted model.",
    "What is our runbook when an LLM leaks PII, and which policy does it break?",
]
INPUT_PLACEHOLDER = "Ask about ADRs, runbooks, security or AI policies…"
WORKING_PLACEHOLDER = "Agent is working…"
ERROR_HINT = "Check that Ollama is running, or switch to dummy mode, then try again."
API_HINT = "Check that the API is running (GOVASSIST_API_URL), then try again."
API_DOWN = "Backend unreachable. Start the API, then reload the page. See README › Run."
EMPTY_ANSWER = "No answer was produced for this question."
DUMMY_BANNER = "Running on the dummy LLM. Answers are canned."
DUMMY_WARNING = "Local model unavailable. Answers are canned and deterministic. See README › LLM modes."

# step status -> (icon, word); the word keeps the state readable without colour
_STATUS = {
    "done": ("✓", "Done"),
    "retry": ("⟳", "Retry"),
    "failed": ("✕", "Failed"),
    "skipped": ("⊘", "Skipped"),
}
_STEP_LABELS = {
    "decompose": "Decompose",
    "extract_compliance_params": "Extract compliance parameters",
    "research_subtask": "Research sub-task",
    "check_completeness": "Completeness check",
    "run_compliance_check": "Compliance check",
    "collect_rule_evidence": "Collect rule evidence",
    "synthesize_answer": "Synthesize answer",
    "verify_answer": "Verify answer",
}


# ---------------------------------------------------------------------- step timeline
def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


_RAG_STEP_LABELS = {"retrieve": "Retrieve", "grade_documents": "Grade", "rewrite_query": "Rewrite query"}


def _step_rows(node: str, update: dict[str, Any]) -> list[dict[str, Any]]:
    """Timeline rows for one node's ``updates`` event (one row per step record)."""
    rows = []
    for step in update.get("steps") or []:
        status = step.get("status", "done")
        label = _STEP_LABELS.get(node, node)
        detail = step.get("detail", "")
        nested: list[str] = []
        if node == "decompose":
            subtasks = update.get("subtasks") or []
            detail = f"split into {_plural(len(subtasks), 'sub-task')}"
            nested = [f"({chr(ord('a') + i)}) {s}" for i, s in enumerate(subtasks)]
        elif node == "extract_compliance_params" and status == "skipped":
            label, detail = "Compliance check skipped", "parameters not determinable"
        elif node == "research_subtask" and update.get("results"):
            i, result = next(iter(update["results"].items()))  # a branch reports its own sub-task
            label = f"Research sub-task {i + 1}"
            if result["no_relevant_sources"]:
                status = "failed"
                found = "no relevant sources"
            else:
                found = f"{_plural(len(result['documents']), 'chunk')}"
            detail = f"{found}, {_plural(result['rewrites_used'], 'rewrite')}"
            if update["attempts"][i] > 1:
                detail += " (extra search)"
            nested = [result["subtask"]] + [
                f"↳ {_RAG_STEP_LABELS.get(s['name'], s['name'])}: {s['detail']}" for s in result.get("rag_steps") or []
            ]
        elif node == "check_completeness" and status == "retry":
            label = "Searching again"
        elif node == "verify_answer" and status == "retry":
            label = "Answer not supported: rewriting"
        rows.append(
            {
                "label": label,
                "detail": detail,
                "nested": nested,
                "status": status,
                "duration": float(step.get("duration") or 0.0),
            }
        )
    return rows


def _row_html(row: dict[str, Any]) -> str:
    icon, word = _STATUS.get(row["status"], ("•", row["status"].capitalize()))
    nested = "".join(f'<div class="ga-step__detail">{escape(line)}</div>' for line in row["nested"])
    return (
        f'<div class="ga-step ga-step--{escape(row["status"])}">'
        f'<span class="ga-icon" aria-hidden="true">{icon}</span>'
        f'<div><span class="ga-step__name">{escape(row["label"])}</span>'
        f'<div class="ga-step__detail">{escape(row["detail"])}</div>{nested}</div>'
        f'<span class="ga-step__duration">{word} · {row["duration"]:.1f} s</span>'
        "</div>"
    )


def _merge(acc: dict[str, Any], update: dict[str, Any]) -> None:
    for key, value in update.items():
        if key == "steps":
            acc.setdefault("steps", []).extend(value)
        elif key in ("results", "attempts"):  # parallel branches each add their own entry
            acc[key] = {**(acc.get(key) or {}), **value}
        else:
            acc[key] = value


# --------------------------------------------------------------------------- one turn
def _run_question(question: str, status) -> dict[str, Any]:
    """Stream the workflow into ``status`` and return the finished turn for the history."""
    turn: dict[str, Any] = {"rows": [], "error": None}
    acc: dict[str, Any] = {}
    start = time.perf_counter()
    try:
        for event in api.stream(question):
            for node, update in event.items():
                _merge(acc, update or {})
                for row in _step_rows(node, update or {}):
                    turn["rows"].append(row)
                    status.markdown(_row_html(row), unsafe_allow_html=True)
        if not str(acc.get("answer") or "").strip():
            turn["error"] = {"kind": "empty"}
    except api.ApiStreamError as exc:  # the workflow failed on the backend
        logger.warning("workflow failed for question %r: %s", question, exc)
        turn["error"] = {"kind": "exception", "message": str(exc), "stopped_at": exc.failed_node}
    except Exception as exc:  # noqa: BLE001 - API unreachable, stream cut: an error card too
        logger.exception("no answer from the API for question %r", question)
        turn["error"] = {"kind": "api", "message": str(exc), "stopped_at": "API"}
    turn["elapsed"] = time.perf_counter() - start
    for key in ("answer", "sources", "compliance_params", "compliance_result"):
        turn[key] = acc.get(key)
    return turn


StatusState = Literal["running", "complete", "error"]


def _status_label(turn: dict[str, Any]) -> tuple[str, StatusState]:
    error = turn.get("error") or {}
    if error.get("kind") in ("exception", "api"):
        return f"Stopped at: {error['stopped_at']}", "error"
    return f"{len(turn['rows'])} steps · {turn['elapsed']:.1f} s", "complete"


# --------------------------------------------------------------------------- renderers
def _render_answer(answer: str) -> None:
    text: list[str] = []

    def flush() -> None:
        if "".join(text).strip():
            st.markdown("\n".join(text))
        text.clear()

    for line in answer.splitlines():
        if line.strip().startswith("Could not answer"):
            flush()
            st.markdown(callout("warning", line.strip()), unsafe_allow_html=True)
        else:
            text.append(line)
    flush()


def _rule_table(results: list[dict[str, Any]]):
    df = pd.DataFrame(
        [
            {
                "Rule": r["rule_id"],
                "Result": "✓ Pass" if r["passed"] else "✕ Fail",
                "Explanation": r["explanation"],
                "Source": r["source"],
            }
            for r in results
        ],
        columns=["Rule", "Result", "Explanation", "Source"],
    )
    failed_row = f"background-color: {SEMANTIC['dangerSubtle']}; color: {TEXT['onDangerSubtle']}"
    return df.style.apply(
        lambda row: [failed_row if row["Result"].endswith("Fail") else ""] * len(row), axis=1
    )


def _render_compliance(params: dict[str, str], result: dict[str, Any]) -> None:
    chips = " ".join(f"<code>{escape(k)}: {escape(v)}</code>" for k, v in params.items())
    with st.container(border=True):
        if "error" in result:
            st.markdown(
                f'<span class="ga-icon" aria-hidden="true">🛡</span> <strong>Compliance check</strong> {chips}',
                unsafe_allow_html=True,
            )
            parameter = result.get("parameter", "a parameter")
            allowed = ", ".join(result.get("allowed_values") or [])
            st.markdown(
                callout("info", f"Compliance check skipped: could not determine {parameter}. Allowed: {allowed}."),
                unsafe_allow_html=True,
            )
            return
        st.markdown(
            f'<span class="ga-icon" aria-hidden="true">🛡</span> <strong>Compliance check</strong> '
            f"{verdict_badge(result['status'])} {chips}",
            unsafe_allow_html=True,
        )
        st.dataframe(_rule_table(result.get("results") or []), hide_index=True, width="stretch")


def _render_sources(sources: list[dict[str, Any]]) -> None:
    st.markdown(f"### Sources ({len(sources)})")
    if not sources:
        st.caption("No sources were found for this question.")
        return
    chips = "".join(source_chip(s["source"], s["section"], s["doc_type"]) for s in sources)
    st.markdown(f"<div>{chips}</div>", unsafe_allow_html=True)


def _render_error(error: dict[str, Any]) -> None:
    if error["kind"] == "empty":
        st.error(f"{EMPTY_ANSWER}\n\n{ERROR_HINT}")
    elif error["kind"] == "api":
        st.error(f"Something went wrong while answering: {error['message']}\n\n{API_HINT}")
    else:
        st.error(f"Something went wrong while answering: {error['message']}\n\n{ERROR_HINT}")


def _render_result(turn: dict[str, Any]) -> None:
    """Answer, compliance card (answer first: the verdict is the demo's last beat), sources."""
    if turn.get("error"):
        _render_error(turn["error"])
        return
    _render_answer(turn["answer"])
    if turn.get("compliance_params") and turn.get("compliance_result"):
        _render_compliance(turn["compliance_params"], turn["compliance_result"])
    _render_sources(turn.get("sources") or [])


def _render_turn(turn: dict[str, Any]) -> None:
    label, state = _status_label(turn)
    with st.status(label, state=state, expanded=False):
        for row in turn["rows"]:
            st.markdown(_row_html(row), unsafe_allow_html=True)
    _render_result(turn)


# ---------------------------------------------------------------------- page sections
def _pill(text: str) -> str:
    return (
        f'<span style="background: {BRAND["accent"]}; color: {BRAND["secondary"]}; '
        f'border-radius: {RADIUS["pill"]}; padding: 0 {SPACING["2"]}; font-size: 0.75rem; '
        f'font-weight: 600;">{escape(text)}</span>'
    )


def _mode_card(llm_status: dict[str, Any] | None) -> str:
    """The LLM the backend uses (``GET /llm``); ``None``: the backend is unreachable."""
    box = (
        f"background: {SURFACE['sidebarRaised']}; border: 1px solid {BORDER['onSidebar']}; "
        f"border-radius: {RADIUS['md']}; padding: {SPACING['3']}; margin-bottom: {SPACING['4']};"
    )
    if llm_status is None:
        return (
            f'<div style="{box}"><span style="color: {SEMANTIC["danger"]};">●</span> LLM: unknown'
            f"{callout('danger', API_DOWN)}</div>"
        )
    if llm_status.get("mode") == "ollama":
        model = llm_status.get("model") or "local model"
        return (
            f'<div style="{box}"><span style="color: {SEMANTIC["success"]};">●</span> '
            f"LLM: local <code>{escape(model)}</code></div>"
        )
    return (
        f'<div style="{box}"><span style="color: {SEMANTIC["warning"]};">●</span> LLM: dummy fallback'
        f"{callout('warning', DUMMY_WARNING)}</div>"
    )


def _submit(question: str) -> None:
    st.session_state.pending = question
    st.rerun()


def _sidebar(llm_status: dict[str, Any] | None) -> None:
    with st.sidebar:
        st.markdown(
            f'<div><span class="ga-icon" style="color: {BRAND["accent"]};" aria-hidden="true">🛡</span> '
            f'<strong style="font-size: 1.5rem;">GovAssist</strong></div>'
            f'<div style="color: {TEXT["onSidebarMuted"]}; font-size: 0.8rem;">'
            "Engineering &amp; AI governance, answered with receipts</div>",
            unsafe_allow_html=True,
        )
        st.markdown(_mode_card(llm_status), unsafe_allow_html=True)
        st.markdown("**Try an example**")
        busy = bool(st.session_state.pending)
        for i, question in enumerate(EXAMPLES):
            if i == 0:
                st.markdown(_pill("Demo"), unsafe_allow_html=True)
            if st.button(question, key=f"example-{i}", width="stretch", disabled=busy):
                _submit(question)
        st.caption("Single-user PoC · local only · $0")


def _hero(slim: bool) -> None:
    if slim:
        st.markdown(
            '<div class="ga-hero" style="min-height: 0; padding: 12px 24px;">'
            '<p class="ga-hero__subtitle" style="margin: 0;">'
            "<strong>GovAssist</strong> · Ask across ADRs, runbooks and policies</p></div>",
            unsafe_allow_html=True,
        )
        return
    pills = "".join(
        f'<span class="ga-hero__pill">{p}</span>'
        for p in ("6-node workflow", "RAG subgraph", "Deterministic compliance tool")
    )
    st.markdown(
        '<div class="ga-hero"><h1 class="ga-hero__title">Ask across ADRs, runbooks and policies</h1>'
        "<p class=\"ga-hero__subtitle\">Every answer shows the agent's steps, its sources and a "
        f"compliance verdict</p>{pills}</div>",
        unsafe_allow_html=True,
    )


def _welcome_cards() -> None:
    for i, (column, question) in enumerate(zip(st.columns(3), EXAMPLES[:3], strict=True)):
        with column:
            if st.button(question, key=f"welcome-{i}", width="stretch"):
                _submit(question)


def _dummy_banner(llm_status: dict[str, Any] | None) -> None:
    if llm_status is None or llm_status.get("mode") == "ollama" or st.session_state.banner_dismissed:
        return
    text, dismiss = st.columns([6, 1])
    with text:
        st.markdown(callout("warning", DUMMY_BANNER), unsafe_allow_html=True)
    with dismiss:
        if st.button("Dismiss", key="dismiss-banner"):
            st.session_state.banner_dismissed = True
            st.rerun()


# ------------------------------------------------------------------------------- page
def main() -> None:
    st.set_page_config(page_title="GovAssist", page_icon="🛡", layout="wide")
    inject_css()
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending", None)
    st.session_state.setdefault("banner_dismissed", False)

    llm_status = api.llm_status()
    pending = st.session_state.pending
    messages = st.session_state.messages

    _sidebar(llm_status)
    _hero(slim=bool(messages or pending))
    _dummy_banner(llm_status)
    if not messages and not pending:
        _welcome_cards()

    for message in messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                _render_turn(message["turn"])

    question = st.chat_input(
        WORKING_PLACEHOLDER if pending else INPUT_PLACEHOLDER,
        disabled=bool(pending),
        key="question",
    )
    if question and not pending:
        _submit(question)

    if pending:
        with st.chat_message("user"):
            st.markdown(pending)
        with st.chat_message("assistant"):
            status = st.status("Agent steps · Working…", state="running", expanded=True)
            turn = _run_question(pending, status)
            label, state = _status_label(turn)
            status.update(label=label, state=state, expanded=False)
            _render_result(turn)
        messages.extend([{"role": "user", "content": pending}, {"role": "assistant", "turn": turn}])
        st.session_state.pending = None
        st.rerun()


main()
