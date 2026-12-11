"""Streamlit chat page ``EPIC-002-ChatPage`` (USR-002-03): ``streamlit run packages/ui/src/govassist/ui/app.py``.

One page in Streamlit's default design: a sidebar (LLM status, example questions) and a
chat column. For each question the page consumes the backend's ``POST /ask/stream``
(:mod:`govassist.ui.client`, the same events as ``workflow.stream()``) and shows, in one
assistant message: the "Agent steps" panel filled live, the answer, the compliance check
and the sources. Errors end the turn with an error message; the page stays usable.
History lives in ``st.session_state`` only.

A question is handled in its own script run: submitting stores it as ``pending`` and
reruns, so the chat input is shown disabled ("Agent is working…") while the agent works;
the finished turn is appended to the history and the page reruns with the input enabled.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Literal

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from govassist.ui import client as api
from govassist.ui.timeline import row_markdown, step_rows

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
SUBTITLE = (
    "Ask across ADRs, runbooks and policies. "
    "Every answer shows the agent's steps, its sources and a compliance verdict."
)
INPUT_PLACEHOLDER = "Ask about ADRs, runbooks, security or AI policies…"
WORKING_PLACEHOLDER = "Agent is working…"
ERROR_HINT = "Check that Ollama is running and the model is pulled, then try again."
API_HINT = "Check that the API is running (GOVASSIST_API_URL), then try again."
API_DOWN = "Backend unreachable. Start the API, then reload the page. See README › Run."
EMPTY_ANSWER = "No answer was produced for this question."
LLM_DOWN = "Questions cannot be answered until the local model is ready. See README › LLM setup."


# ----------------------------------------------------------------------- turn state
def _merge(acc: dict[str, Any], update: dict[str, Any]) -> None:
    """Fold one node's update into the turn's state, as the workflow's reducers do."""
    for key, value in update.items():
        if key == "steps":
            acc.setdefault("steps", []).extend(value)
        elif key in ("results", "attempts"):  # parallel branches each add their own entry
            acc[key] = {**(acc.get(key) or {}), **value}
        else:
            acc[key] = value


# --------------------------------------------------------------------------- one turn
def _run_question(question: str, status: DeltaGenerator) -> dict[str, Any]:
    """Stream the workflow into ``status`` and return the finished turn for the history."""
    turn: dict[str, Any] = {"rows": [], "error": None}
    acc: dict[str, Any] = {}
    start = time.perf_counter()
    try:
        for event in api.stream(question):
            for node, update in event.items():
                _merge(acc, update or {})
                for row in step_rows(node, update or {}):
                    turn["rows"].append(row)
                    status.markdown(row_markdown(row))
        if not str(acc.get("answer") or "").strip():
            turn["error"] = {"kind": "empty"}
    except api.ApiStreamError as exc:  # the workflow failed on the backend
        logger.warning("workflow failed for question %r: %s", question, exc)
        turn["error"] = {"kind": "exception", "message": str(exc), "stopped_at": exc.failed_node}
    except Exception as exc:  # API unreachable, stream cut: an error message too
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
def _render_compliance(params: dict[str, str], result: dict[str, Any]) -> None:
    with st.container(border=True):
        if "error" in result:
            parameter = result.get("parameter", "a parameter")
            allowed = ", ".join(result.get("allowed_values") or [])
            st.info(f"Compliance check skipped: could not determine {parameter}. Allowed: {allowed}.")
            return
        st.markdown(f"**Compliance check: {result['status'].upper()}**")
        st.markdown(" ".join(f"`{key}: {value}`" for key, value in params.items()))
        rules = [
            {
                "Rule": rule["rule_id"],
                "Result": "Pass" if rule["passed"] else "Fail",
                "Explanation": rule["explanation"],
                "Source": rule["source"],
            }
            for rule in result.get("results") or []
        ]
        st.dataframe(rules, hide_index=True)


def _render_sources(sources: list[dict[str, Any]]) -> None:
    st.subheader(f"Sources ({len(sources)})")
    if not sources:
        st.caption("No sources were found for this question.")
        return
    st.markdown("\n".join(f"- {s['doc_type']}: `{s['source']}` ({s['section']})" for s in sources))


def _render_error(error: dict[str, Any]) -> None:
    if error["kind"] == "empty":
        st.error(f"{EMPTY_ANSWER}\n\n{ERROR_HINT}")
    elif error["kind"] == "api":
        st.error(f"Something went wrong while answering: {error['message']}\n\n{API_HINT}")
    else:
        st.error(f"Something went wrong while answering: {error['message']}\n\n{ERROR_HINT}")


def _render_result(turn: dict[str, Any]) -> None:
    """Answer, compliance check (answer first: the verdict is the demo's last beat), sources."""
    if turn.get("error"):
        _render_error(turn["error"])
        return
    st.markdown(turn["answer"])
    if turn.get("compliance_params") and turn.get("compliance_result"):
        _render_compliance(turn["compliance_params"], turn["compliance_result"])
    _render_sources(turn.get("sources") or [])


def _render_turn(turn: dict[str, Any]) -> None:
    label, state = _status_label(turn)
    with st.status(label, state=state, expanded=False):
        for row in turn["rows"]:
            st.markdown(row_markdown(row))
    _render_result(turn)


# ---------------------------------------------------------------------- page sections
def _render_llm_status(llm_status: dict[str, Any] | None) -> None:
    """The LLM the backend uses (``GET /llm``); ``None``: the backend is unreachable."""
    if llm_status is None:
        st.error(f"LLM: unknown. {API_DOWN}")
    elif llm_status.get("available"):
        st.success(f"LLM: local `{llm_status.get('model') or 'local model'}`")
    else:
        reason = llm_status.get("error") or "the local model is not ready"
        st.error(f"LLM: unavailable. {reason} {LLM_DOWN}")


def _submit(question: str) -> None:
    st.session_state.pending = question
    st.rerun()


def _sidebar(llm_status: dict[str, Any] | None) -> None:
    with st.sidebar:
        _render_llm_status(llm_status)
        st.subheader("Try an example")
        busy = bool(st.session_state.pending)
        for i, question in enumerate(EXAMPLES):
            if st.button(question, key=f"example-{i}", width="stretch", disabled=busy):
                _submit(question)
        st.caption("Single-user PoC · local only")


# ------------------------------------------------------------------------------- page
def main() -> None:
    """Render the page for one Streamlit script run."""
    st.set_page_config(page_title="GovAssist", layout="wide")
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending", None)

    llm_status = api.llm_status()
    pending = st.session_state.pending
    messages = st.session_state.messages

    _sidebar(llm_status)
    st.title("GovAssist")
    st.caption(SUBTITLE)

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


if __name__ == "__main__":  # streamlit run (and AppTest) execute the page as __main__
    main()
