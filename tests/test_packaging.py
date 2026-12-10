"""EPIC-003 task 8: Docker packaging, README, demo screenshot and demo script.

Covers USR-003-03/AC-1..3 and USR-001-03/AC-3 as far as they are machine-checkable:
the container files are shaped as the RFC says, ``start.sh`` builds the index only when
it is absent, and the README holds every required section with the committed numbers.
The container build itself and the "newcomer follows the README" walk are manual checks
(QA strategy, section 5).
"""
from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = ROOT / "Dockerfile"
START_SH = ROOT / "start.sh"
DOCKERIGNORE = ROOT / ".dockerignore"
COMPOSE = ROOT / "docker-compose.yml"
README = ROOT / "README.md"
DEMO_PNG = ROOT / "docs" / "demo.png"
DEMO_SCRIPT = ROOT / "docs" / "demo-script.md"

README_SECTIONS = (
    "Problem",
    "Architecture",
    "Design decisions",
    "Run",
    "LLM modes and trade-offs",
    "Evaluation results",
    "Load-test results",
    "Limitations",
)


def _text(path: Path) -> str:
    assert path.is_file(), f"{path.relative_to(ROOT)} is missing"
    return path.read_text(encoding="utf-8")


def _instructions(dockerfile: str) -> list[tuple[str, str]]:
    """(INSTRUCTION, arguments) pairs, with line continuations joined."""
    joined = re.sub(r"\\\s*\n", " ", dockerfile)
    out = []
    for raw in joined.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        keyword, _, rest = line.partition(" ")
        out.append((keyword.upper(), rest.strip()))
    return out


def _readme_sections(readme: str) -> dict[str, str]:
    """Level-2 heading -> body text."""
    sections: dict[str, str] = {}
    current = None
    for line in readme.splitlines():
        match = re.match(r"^## (.+?)\s*$", line)
        if match:
            current = match.group(1)
            sections[current] = ""
        elif current is not None:
            sections[current] += line + "\n"
    return sections


def _section(readme: str, title: str) -> str:
    sections = _readme_sections(readme)
    for heading, body in sections.items():
        if heading.lower().startswith(title.lower()):
            return body
    raise AssertionError(f"README has no '## {title}' section; found {list(sections)}")


# --- Dockerfile (USR-003-03/AC-1) -------------------------------------------


def test_dockerfile_uses_python_311_slim_and_pinned_requirements():
    instructions = _instructions(_text(DOCKERFILE))
    froms = [args for kw, args in instructions if kw == "FROM"]
    assert froms and froms[0].startswith("python:3.11-slim")
    runs = " ".join(args for kw, args in instructions if kw == "RUN")
    assert "pip install" in runs and "requirements.txt" in runs


def test_dockerfile_bakes_the_embedding_model_at_build_time():
    runs = " ".join(args for kw, args in _instructions(_text(DOCKERFILE)) if kw == "RUN")
    assert "all-MiniLM-L6-v2" in runs or "EMBEDDING_MODEL" in runs
    assert "SentenceTransformer" in runs


def test_dockerfile_copies_code_and_data_and_runs_start_sh_on_8501():
    instructions = _instructions(_text(DOCKERFILE))
    copies = " ".join(args for kw, args in instructions if kw == "COPY")
    for item in ("govassist", "data", "start.sh", ".streamlit"):
        assert item in copies, f"Dockerfile does not COPY {item}"
    assert any(kw == "EXPOSE" and "8501" in args for kw, args in instructions)
    entry = [args for kw, args in instructions if kw == "ENTRYPOINT"]
    assert entry and "start.sh" in entry[-1]


def test_dockerfile_defaults_ollama_to_the_docker_host():
    envs = " ".join(args for kw, args in _instructions(_text(DOCKERFILE)) if kw == "ENV")
    assert re.search(r"OLLAMA_BASE_URL[= ]\"?http://host\.docker\.internal:11434", envs)


def test_dockerignore_keeps_local_state_out_of_the_image():
    entries = {line.strip().rstrip("/") for line in _text(DOCKERIGNORE).splitlines()}
    for entry in (".chroma", ".git", ".venv", "__pycache__", ".pytest_cache"):
        assert entry in entries or f"**/{entry}" in entries, f".dockerignore misses {entry}"


# --- start.sh: index on first start, reused on restart (task check b) -------


@pytest.fixture
def fake_tools(tmp_path):
    """A PATH holding fake ``python`` and ``streamlit`` that log their arguments."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "calls.log"
    for name in ("python", "streamlit"):
        tool = bin_dir / name
        script = f'#!/bin/sh\necho "{name} $*" >> "{log}"\n'
        if name == "python":
            # ingest creates the index folder, as the real one does
            script += (
                'mkdir -p "$GOVASSIST_CHROMA_DIR" '
                '&& touch "$GOVASSIST_CHROMA_DIR/chroma.sqlite3"\n'
            )
        tool.write_text(script)
        tool.chmod(tool.stat().st_mode | stat.S_IEXEC)
    return bin_dir, log


def _run_start(fake_tools, chroma_dir: Path) -> tuple[subprocess.CompletedProcess, list[str]]:
    bin_dir, log = fake_tools
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "GOVASSIST_CHROMA_DIR": str(chroma_dir),
    }
    proc = subprocess.run(
        ["sh", str(START_SH)], env=env, capture_output=True, text=True, timeout=30, check=False
    )
    calls = log.read_text().splitlines() if log.exists() else []
    log.unlink(missing_ok=True)
    return proc, calls


def test_start_sh_is_executable():
    assert START_SH.is_file()
    assert os.access(START_SH, os.X_OK), "start.sh must be executable (it is the ENTRYPOINT)"


def test_start_sh_builds_the_index_on_first_start_then_reuses_it(fake_tools, tmp_path):
    chroma = tmp_path / "index"

    proc, calls = _run_start(fake_tools, chroma)
    assert proc.returncode == 0, proc.stderr
    assert calls[0] == "python -m govassist.ingest"
    assert calls[-1].startswith("streamlit run govassist/ui/app.py")
    assert "--server.port 8501" in calls[-1] and "--server.address 0.0.0.0" in calls[-1]

    proc, calls = _run_start(fake_tools, chroma)  # restart: the index exists now
    assert proc.returncode == 0, proc.stderr
    assert not any("govassist.ingest" in call for call in calls)
    assert calls[-1].startswith("streamlit run govassist/ui/app.py")


def test_start_sh_builds_the_index_into_an_empty_volume(fake_tools, tmp_path):
    chroma = tmp_path / "volume"
    chroma.mkdir()  # a fresh named volume is an existing but empty folder

    proc, calls = _run_start(fake_tools, chroma)
    assert proc.returncode == 0, proc.stderr
    assert calls[0] == "python -m govassist.ingest"


# --- docker-compose.yml (optional, per the RFC) -----------------------------


def test_compose_runs_the_app_on_8501_and_reaches_ollama_on_the_host():
    compose = yaml.safe_load(_text(COMPOSE))
    app = compose["services"]["app"]
    build = app.get("build")
    assert build == "." or (isinstance(build, dict) and build.get("context") == ".")
    assert any(str(p).startswith("8501:8501") for p in app["ports"])
    assert "host.docker.internal:host-gateway" in app.get("extra_hosts", [])


def test_compose_ollama_service_is_optional():
    services = yaml.safe_load(_text(COMPOSE))["services"]
    assert "ollama" in services
    assert services["ollama"].get("profiles"), "the ollama service must sit behind a profile"
    assert not services["app"].get("profiles"), "the app must start without any profile"


# --- README (USR-003-03/AC-3, USR-001-03/AC-3) ------------------------------


def test_readme_has_every_required_section():
    headings = list(_readme_sections(_text(README)))
    for title in README_SECTIONS:
        found = any(h.lower().startswith(title.lower()) for h in headings)
        assert found, f"README misses '## {title}'"


def test_readme_architecture_embeds_the_workflow_diagram_and_rag_contract():
    readme = _text(README)
    # A subprocess, so this test does not leave govassist.workflow imported for the
    # RAG subgraph's "standalone, no workflow module" test.
    mermaid = subprocess.run(
        [sys.executable, "-c", "from govassist import workflow; print(workflow.export_mermaid())"],
        cwd=ROOT,
        env={**os.environ, "LLM_PROVIDER": "dummy"},
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    ).stdout

    assert "```mermaid" in _section(readme, "Architecture")
    assert mermaid.strip() in readme, "README diagram is not export_mermaid()'s output"
    architecture = _section(readme, "Architecture")
    contract = (
        "rag_graph", "question", "documents", "rewrites_used", "steps", "no_relevant_sources"
    )
    for key in contract:
        assert key in architecture, f"RAG subgraph contract misses {key}"
    assert "check_compliance" in architecture


def test_readme_run_guide_has_docker_and_local_commands():
    run = _section(_text(README), "Run")
    for command in (
        "docker build -t govassist .",
        "docker run",
        "-p 8501:8501",
        "docker compose",
        "pip install -r requirements.txt",
        "python -m govassist.ingest",
        "streamlit run govassist/ui/app.py",
        "pytest -q",
    ):
        assert command in run, f"Run section misses `{command}`"


def test_readme_llm_section_explains_install_switch_and_trade_offs():
    llm = _section(_text(README), "LLM modes and trade-offs")
    assert "ollama pull llama3.2:3b" in llm
    assert "LLM_PROVIDER=dummy" in llm and "LLM_PROVIDER=ollama" in llm
    assert "OLLAMA_BASE_URL" in llm
    lowered = llm.lower()
    assert "latency" in lowered and "quality" in lowered


def test_readme_evaluation_numbers_match_the_committed_results():
    results = _text(ROOT / "eval" / "results.md")
    overall = re.search(r"\*\*Overall score: ([0-9.]+)\*\*", results).group(1)
    section = _section(_text(README), "Evaluation results")
    assert overall in section
    assert "eval/results.md" in section
    assert "dummy" in section.lower(), "README must say which LLM mode produced the numbers"


def test_readme_load_test_numbers_match_the_committed_report():
    report = json.loads(_text(ROOT / "loadtest" / "report.json"))
    section = _section(_text(README), "Load-test results")
    latency = report["latency_s"]
    for key in ("p50", "p95", "max"):
        assert f"{latency[key]:.3f} s" in section, f"README {key} differs from report.json"
    assert f"{report['throughput_qps']:.2f}" in section
    assert str(report["successes"]) in section and str(report["errors"]) in section
    assert report["bottleneck"].lower() in section.lower()
    assert "loadtest/report.md" in section
    bullet = re.compile(r"^\s*(-|\d+\.)\s+\*\*")
    suggestions = [line for line in section.splitlines() if bullet.match(line)]
    assert 1 <= len(suggestions) <= 2, "README must list 1-2 optimization suggestions"


def test_readme_shows_the_demo_screenshot_and_links_the_demo_script():
    readme = _text(README)
    assert re.search(r"!\[[^\]]*\]\(docs/demo\.png\)", readme)
    assert "docs/demo-script.md" in readme


def test_readme_has_no_todo_placeholders():
    assert "TODO" not in _text(README)


# --- Screenshot and demo script ---------------------------------------------


def test_demo_screenshot_is_a_png():
    assert DEMO_PNG.is_file()
    assert DEMO_PNG.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert DEMO_PNG.stat().st_size > 10_000, "the screenshot looks empty"


def test_demo_script_walks_the_ten_minute_storyline():
    script = _text(DEMO_SCRIPT)
    lowered = script.lower()
    assert "10" in script and "minute" in lowered
    assert "demo" in lowered and "example" in lowered  # click the Demo example
    assert "steps" in lowered and "sources" in lowered
    assert "fail" in lowered and "badge" in lowered  # ends on the red FAIL badge
    assert "LLM_PROVIDER=dummy" in script  # the fallback if the model is not ready
