"""Shared fixtures for every test kind (tests/unit, integration, e2e, packaging).

All tests run with the test double :class:`tests.support.dummy_llm.DummyLLM` in place of Ollama,
and a throw-away index. Constants shared by test files live in :mod:`tests.support.helpers`.
"""

import pytest

from tests.support.dummy_llm import DUMMY_RELEVANCE_MAX_DISTANCE, DummyLLM
from tests.support.helpers import KB_DIR


@pytest.fixture(autouse=True)
def _no_dotenv(monkeypatch):
    """A developer's own ``.env`` must not change what the tests see."""
    from govassist.core import config
    from govassist.ui import client

    monkeypatch.setitem(config.Settings.model_config, "env_file", None)
    monkeypatch.setitem(client.UiSettings.model_config, "env_file", None)


@pytest.fixture(autouse=True)
def _dummy_llm(monkeypatch):
    """``get_llm()`` serves the dummy instead of connecting to Ollama."""
    from govassist.api import llm
    from govassist.api.llm import factory

    monkeypatch.setattr(factory, "connect", lambda model, base_url: DummyLLM())
    # The dummy says "yes" to every chunk: the distance gate decides relevance instead.
    monkeypatch.setenv("GOVASSIST_GRADE_MAX_DISTANCE", DUMMY_RELEVANCE_MAX_DISTANCE)
    monkeypatch.delenv("GOVASSIST_OLLAMA_BASE_URL", raising=False)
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
