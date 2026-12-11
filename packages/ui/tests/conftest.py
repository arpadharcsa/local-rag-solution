"""UI-test fixtures: the page talks to the real API, served in-process (no socket)."""

import pytest
from fastapi.testclient import TestClient

from govassist.api import server
from govassist.ui import client


@pytest.fixture(autouse=True)
def _api_in_process(monkeypatch):
    """Every ``client.get_client()`` is FastAPI's TestClient over the real app (an httpx.Client)."""
    monkeypatch.setattr(client, "get_client", lambda: TestClient(server.app))
