"""The documentation in ``docs/``, as far as it is machine-checkable.

The Structurizr workspace must model every node of the main workflow and of the RAG subgraph,
the compose service that serves it must stay an optional viewer on localhost, and every relative
link in the Markdown docs must point to a file that exists. Whether the DSL parses is checked
by the Structurizr image itself (``validate``; see ``docs/README.md``), not here.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

from tests.support.helpers import ROOT

DOCS = ROOT / "docs"
WORKSPACE = DOCS / "architecture" / "workspace.dsl"
COMPOSE = ROOT / "docker-compose.yml"

_FENCED_CODE = re.compile(r"^```.*?^```", re.S | re.M)
_LINK_TARGET = re.compile(r"\]\(([^)\s]+)\)")
_NOT_A_FILE = ("http://", "https://", "mailto:", "embed:", "#")


def _graph_node_names() -> list[str]:
    """The node names of both compiled graphs (read in a subprocess, like the README diagram test).

    A subprocess, so this test does not leave govassist.api.workflow imported for the RAG
    subgraph's "standalone, no workflow module" test.
    """
    script = (
        "import json; from govassist.api.workflow import workflow_graph; "
        "from govassist.api.rag.graph import rag_graph; "
        "print(json.dumps([*workflow_graph.nodes, *rag_graph.nodes]))"
    )
    out = subprocess.run(
        [sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=120, check=True
    ).stdout
    return [name for name in json.loads(out) if not name.startswith("__")]


def _markdown_files() -> list[Path]:
    return [ROOT / "README.md", *sorted(DOCS.rglob("*.md"))]


def _relative_links(markdown: str) -> list[str]:
    """Link targets outside code blocks that point into the repository (fragments dropped)."""
    prose = _FENCED_CODE.sub("", markdown)
    targets = (target for target in _LINK_TARGET.findall(prose) if not target.startswith(_NOT_A_FILE))
    return [target.split("#", 1)[0] for target in targets]


def test_structurizr_workspace_names_every_workflow_and_rag_node():
    dsl = WORKSPACE.read_text(encoding="utf-8")
    names = _graph_node_names()

    assert len(names) == 11, f"expected 8 workflow + 3 RAG nodes, found {names}"
    missing = [name for name in names if f'component "{name}"' not in dsl]
    assert not missing, f"workspace.dsl models no component for {missing}"


def test_compose_structurizr_is_an_optional_viewer_on_localhost():
    service = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]["structurizr"]

    assert service["profiles"] == ["docs"]
    assert service["image"].startswith("structurizr/structurizr:") and "@sha256:" in service["image"]
    assert service["command"] == ["local"]
    assert all(str(port).startswith("127.0.0.1:") for port in service["ports"]), "Structurizr has no authentication"
    assert "./docs/architecture:/usr/local/structurizr" in service["volumes"]


def test_docs_relative_links_resolve():
    broken = [
        f"{path.relative_to(ROOT)} -> {target}"
        for path in _markdown_files()
        for target in _relative_links(path.read_text(encoding="utf-8"))
        if not (path.parent / target).exists()
    ]
    assert not broken, f"broken links: {broken}"
