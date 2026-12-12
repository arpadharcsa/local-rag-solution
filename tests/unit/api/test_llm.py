"""LLM client tests. Ollama is always mocked."""

from typing import get_args

import pytest

from govassist.api import llm
from govassist.api.llm import factory, ollama
from govassist.api.prompts import PROMPTS, PromptKind
from govassist.core.timing import TimingAccumulator, use_accumulator

REAL_CONNECT = factory.connect  # saved before tests/conftest.py replaces it with the dummy


@pytest.fixture
def real_ollama_client(monkeypatch):
    """``get_llm()`` connects to (a mocked) Ollama again, as in production."""
    monkeypatch.setattr(factory, "connect", REAL_CONNECT)


def test_calls_are_timed_by_prompt_kind():
    with use_accumulator(TimingAccumulator()) as acc:
        llm.get_llm().invoke("grade", "x")
        llm.get_llm().invoke("grade", "y")
        llm.get_llm().invoke("rewrite", "q")
    calls = acc.calls()
    assert len(calls["llm.grade"]) == 2 and len(calls["llm.rewrite"]) == 1


# ---- Ollama not ready: get_llm() fails loudly ---------------------------------------
@pytest.mark.usefixtures("real_ollama_client")
def test_unreachable_ollama_raises_llm_unavailable(monkeypatch):
    def refuse(base_url, timeout):
        raise ConnectionError("refused")

    monkeypatch.setattr(ollama, "_fetch_tags", refuse)

    with pytest.raises(llm.LLMUnavailableError, match="unreachable at http://localhost:11434"):
        llm.get_llm()


@pytest.mark.usefixtures("real_ollama_client")
def test_ping_uses_two_second_timeout(monkeypatch):
    seen = {}

    def fake(base_url, timeout):
        seen["timeout"] = timeout
        raise TimeoutError

    monkeypatch.setattr(ollama, "_fetch_tags", fake)

    with pytest.raises(llm.LLMUnavailableError):
        llm.get_llm()
    assert seen["timeout"] == 2


@pytest.mark.usefixtures("real_ollama_client")
def test_missing_model_raises_with_the_pull_command(monkeypatch):
    monkeypatch.setattr(ollama, "_fetch_tags", lambda b, t: ["mistral:7b"])

    with pytest.raises(llm.LLMUnavailableError, match=r"ollama pull llama3\.2:3b"):
        llm.get_llm()


@pytest.mark.usefixtures("real_ollama_client")
def test_a_failure_is_not_cached_so_a_model_pulled_later_is_used(monkeypatch):
    tags = []  # the model is still downloading
    monkeypatch.setattr(ollama, "_fetch_tags", lambda b, t: list(tags))
    monkeypatch.setattr(ollama, "_build_chat_model", lambda m, b, t, n: _FakeChat())
    with pytest.raises(llm.LLMUnavailableError):
        llm.get_llm()

    tags.append("llama3.2:3b")  # the pull finished
    client = llm.get_llm()

    assert client.model == "llama3.2:3b"


@pytest.mark.usefixtures("real_ollama_client")
def test_a_working_client_is_cached_and_not_probed_again(monkeypatch):
    probes = []
    monkeypatch.setattr(ollama, "_fetch_tags", lambda b, t: probes.append(1) or ["llama3.2:3b"])
    monkeypatch.setattr(ollama, "_build_chat_model", lambda m, b, t, n: _FakeChat())

    first = llm.get_llm()

    assert llm.get_llm() is first and len(probes) == 1


# ---- ollama path, no API key, localhost only ----------------------
class _FakeChat:
    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)

        class R:
            content = "  hello from local model "

        return R()


@pytest.mark.usefixtures("real_ollama_client")
def test_ollama_client_uses_local_model_without_api_key(monkeypatch):
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    fake = _FakeChat()
    built = {}

    def fake_build(model, base_url, timeout, max_tokens):
        built.update(model=model, base_url=base_url, timeout=timeout)
        built.setdefault("max_tokens", {})[max_tokens] = True
        return fake

    monkeypatch.setattr(ollama, "_fetch_tags", lambda b, t: ["llama3.2:3b"])
    monkeypatch.setattr(ollama, "_build_chat_model", fake_build)
    client = llm.get_llm()
    assert client.model == "llama3.2:3b"
    assert client.invoke("answer", "Say hello") == "hello from local model"
    assert built["base_url"] == "http://localhost:11434"
    assert built["model"] == "llama3.2:3b"
    # system instruction for the kind + the user's text were sent
    roles = [m[0] for m in fake.calls[0]]
    assert roles == ["system", "human"]


def test_default_base_url_is_localhost_and_env_overrides(monkeypatch):
    from govassist.core import config

    assert config.get_settings().ollama_base_url == "http://localhost:11434"
    monkeypatch.setenv("GOVASSIST_OLLAMA_BASE_URL", "http://host.docker.internal:11434/")
    assert config.get_settings().ollama_base_url == "http://host.docker.internal:11434"


def test_model_name_present_matching():
    assert ollama._model_present("llama3.2:3b", ["llama3.2:3b"])
    assert ollama._model_present("llama3.2", ["llama3.2:latest"])
    assert not ollama._model_present("llama3.2:3b", ["llama3.2:1b"])


@pytest.mark.usefixtures("real_ollama_client")
def test_every_prompt_kind_has_an_output_cap(monkeypatch):
    """A small model can loop; every Ollama call must have a num_predict cap."""
    caps = {}
    monkeypatch.setattr(ollama, "_fetch_tags", lambda b, t: ["llama3.2:3b"])
    monkeypatch.setattr(ollama, "_build_chat_model", lambda m, b, t, n: caps.setdefault(n, object()))
    client = llm.get_llm()
    caps_by_kind = {kind: spec.max_tokens for kind, spec in PROMPTS.items()}
    assert set(caps_by_kind) == set(get_args(PromptKind))
    assert all(0 < n <= 1000 for n in caps_by_kind.values())
    assert caps_by_kind["grade"] <= 10  # a one-word answer
    assert set(client._chats) == set(get_args(PromptKind))


@pytest.mark.usefixtures("real_ollama_client")
def test_a_structured_call_constrains_ollama_to_the_schema(monkeypatch):
    structured = {}

    class StructuredChat(_FakeChat):
        def with_structured_output(self, schema, method):
            structured.update(schema=schema, method=method)
            return self

        def invoke(self, messages):
            super().invoke(messages)
            return llm.Verdict("yes")

    monkeypatch.setattr(ollama, "_fetch_tags", lambda b, t: ["llama3.2:3b"])
    monkeypatch.setattr(ollama, "_build_chat_model", lambda m, b, t, n: StructuredChat())

    assert llm.get_llm().invoke_structured("grade", "Question: q", llm.Verdict).yes
    assert structured == {"schema": llm.Verdict, "method": "json_schema"}


def test_structured_calls_are_timed_by_prompt_kind():
    with use_accumulator(TimingAccumulator()) as acc:
        llm.get_llm().invoke_structured("grade", "x", llm.Verdict)
    assert len(acc.calls()["llm.grade"]) == 1


def test_ollama_client_passes_the_cap_to_chatollama():
    chat = ollama._build_chat_model("llama3.2:3b", "http://localhost:11434", 30, 64)
    assert chat.num_predict == 64 and chat.temperature == 0
