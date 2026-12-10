"""USR-001-03: LLM client (ollama / dummy) tests. Ollama is always mocked."""
import json
import logging

import pytest

from govassist import llm
from govassist.timing import TimingAccumulator, use_accumulator

DEMO = (
    "We plan to host a customer-data chatbot in a non-EU region using a third-party model: "
    "which ADRs, security policies and incident runbooks apply?"
)


# ---- USR-001-03/AC-2: dummy provider --------------------------------------------
def test_dummy_provider_is_deterministic_and_logs_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="govassist.llm"):
        client = llm.get_llm()
    assert client.mode == "dummy"
    assert any("dummy" in r.message.lower() and r.levelno == logging.WARNING for r in caplog.records)
    for kind, prompt in [("grade", "Question: q\nChunk: c"), ("rewrite", "q"), ("decompose", DEMO),
                         ("extract_params", DEMO), ("answer", "- a chunk")]:
        assert client.invoke(kind, prompt) == client.invoke(kind, prompt)


def test_dummy_grade_and_rewrite_contract():
    client = llm.get_llm()
    assert client.invoke("grade", "anything") == "yes"
    rewritten = client.invoke("rewrite", "q")
    assert rewritten.startswith("q ") and len(rewritten) > 2
    # a second rewrite of the rewritten query adds a different keyword
    assert client.invoke("rewrite", rewritten) != rewritten


def test_dummy_decompose_multi_topic_gives_2_to_4_subtasks():
    subtasks = json.loads(llm.get_llm().invoke("decompose", DEMO))
    assert 2 <= len(subtasks) <= 4
    assert all(isinstance(s, str) and s for s in subtasks)
    assert len(subtasks) == 3


def test_dummy_decompose_single_topic_gives_one_subtask():
    q = "Which region may we host customer data in?"
    assert json.loads(llm.get_llm().invoke("decompose", q)) == [q]


def test_dummy_extract_params_demo_question():
    params = json.loads(llm.get_llm().invoke("extract_params", DEMO))
    assert params == {"data_type": "customer_pii", "hosting_region": "us-east", "model_type": "third_party_api"}


def test_dummy_extract_params_undeterminable_gives_nulls():
    params = json.loads(llm.get_llm().invoke("extract_params", "How do we rotate secrets?"))
    assert params == {"data_type": None, "hosting_region": None, "model_type": None}


def test_dummy_answer_is_template_from_chunks():
    prompt = "Question: x\nContext:\n- [a.md] EU only\n- [b.md] No third party\nCompliance: FAIL DR-01\nUnanswered: sub-task 2"
    answer = llm.get_llm().invoke("answer", prompt)
    for needle in ("a.md", "b.md", "DR-01", "Unanswered"):
        assert needle in answer


def test_unknown_prompt_kind_rejected():
    with pytest.raises(ValueError):
        llm.get_llm().invoke("poetry", "x")


def test_calls_are_timed_by_prompt_kind():
    with use_accumulator(TimingAccumulator()) as acc:
        llm.get_llm().invoke("grade", "x")
        llm.get_llm().invoke("grade", "y")
        llm.get_llm().invoke("rewrite", "q")
    calls = acc.calls()
    assert len(calls["llm.grade"]) == 2 and len(calls["llm.rewrite"]) == 1


# ---- USR-001-03/AC-2: fallback when Ollama is unreachable -------------------------
def test_unreachable_ollama_falls_back_to_dummy(monkeypatch, caplog):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")

    def boom(base_url, timeout):
        raise ConnectionError("refused")

    monkeypatch.setattr(llm, "_fetch_tags", boom)
    with caplog.at_level(logging.WARNING, logger="govassist.llm"):
        client = llm.get_llm()
    assert client.mode == "dummy"
    assert any(r.levelno == logging.WARNING and "unreachable" in r.message for r in caplog.records)


def test_ping_uses_two_second_timeout(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    seen = {}

    def fake(base_url, timeout):
        seen["timeout"] = timeout
        raise TimeoutError

    monkeypatch.setattr(llm, "_fetch_tags", fake)
    llm.get_llm()
    assert seen["timeout"] == 2


def test_missing_model_falls_back_to_dummy(monkeypatch, caplog):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setattr(llm, "_fetch_tags", lambda b, t: ["mistral:7b"])
    with caplog.at_level(logging.WARNING, logger="govassist.llm"):
        client = llm.get_llm()
    assert client.mode == "dummy"
    assert any("llama3.2:3b" in r.message for r in caplog.records)


# ---- USR-001-03/AC-1: ollama path, no API key, localhost only ----------------------
class _FakeChat:
    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)

        class R:
            content = "  hello from local model "

        return R()


def test_ollama_mode_uses_local_model_without_api_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    fake = _FakeChat()
    built = {}

    def fake_build(model, base_url, timeout):
        built.update(model=model, base_url=base_url, timeout=timeout)
        return fake

    monkeypatch.setattr(llm, "_fetch_tags", lambda b, t: ["llama3.2:3b"])
    monkeypatch.setattr(llm, "_build_chat_model", fake_build)
    client = llm.get_llm()
    assert client.mode == "ollama"
    assert client.invoke("answer", "Say hello") == "hello from local model"
    assert built["base_url"] == "http://localhost:11434"
    assert built["model"] == "llama3.2:3b"
    # system instruction for the kind + the user's text were sent
    roles = [m[0] for m in fake.calls[0]]
    assert roles == ["system", "human"]


def test_default_base_url_is_localhost_and_env_overrides(monkeypatch):
    from govassist import config

    assert config.ollama_base_url() == "http://localhost:11434"
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434/")
    assert config.ollama_base_url() == "http://host.docker.internal:11434"


def test_model_name_present_matching():
    assert llm._model_present("llama3.2:3b", ["llama3.2:3b"])
    assert llm._model_present("llama3.2", ["llama3.2:latest"])
    assert not llm._model_present("llama3.2:3b", ["llama3.2:1b"])


def test_provider_switch_via_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "dummy")
    assert llm.get_llm().mode == "dummy"
