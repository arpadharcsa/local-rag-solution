"""Shared fixtures for every test folder (tests/ and packages/*/tests/).

All tests run with the dummy LLM and a throw-away index. Constants shared by test files
live in :mod:`tests.helpers`.
"""
import pytest

from tests.helpers import KB_DIR


@pytest.fixture(autouse=True)
def _dummy_llm(monkeypatch):
    from govassist.api import llm

    monkeypatch.setenv("LLM_PROVIDER", "dummy")
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    llm.reset_llm_cache()
    yield
    llm.reset_llm_cache()


@pytest.fixture(scope="session")
def sample_index(tmp_path_factory):
    """The real sample KB ingested once into a temporary Chroma folder."""
    from govassist import ingest

    path = tmp_path_factory.mktemp("chroma")
    summary = ingest.ingest(kb_dir=KB_DIR, chroma_dir=path)
    return {"path": path, "summary": summary}


@pytest.fixture
def index_env(monkeypatch, sample_index):
    """Point the app at the sample index (search() with no explicit folder)."""
    monkeypatch.setenv("GOVASSIST_CHROMA_DIR", str(sample_index["path"]))
    return sample_index
