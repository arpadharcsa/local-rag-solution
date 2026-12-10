"""Shared fixtures. All tests run with the dummy LLM and a throw-away index."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIXTURES = Path(__file__).parent / "fixtures"
DEMO_QUESTION = (
    "We plan to host a customer-data chatbot in a non-EU region using a third-party model: "
    "which ADRs, security policies and incident runbooks apply?"
)


@pytest.fixture(autouse=True)
def _dummy_llm(monkeypatch):
    from govassist import llm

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
    summary = ingest.ingest(chroma_dir=path)
    return {"path": path, "summary": summary}


@pytest.fixture
def index_env(monkeypatch, sample_index):
    """Point the app at the sample index (search() with no explicit folder)."""
    monkeypatch.setenv("GOVASSIST_CHROMA_DIR", str(sample_index["path"]))
    return sample_index
