"""EPIC-003 task 8: Docker packaging, README, demo screenshot and demo script.

Covers USR-003-03/AC-1..3 and USR-001-03/AC-3 as far as they are machine-checkable, for
the uv workspace layout: one Dockerfile with an ``ingest``, ``api`` and ``ui`` target built
from ``uv.lock``; compose runs ingestion as a one-shot job before the API, and the UI after
it; the README holds every required section with the committed numbers. The container
build itself and the "newcomer follows the README" walk are manual checks (QA strategy,
section 5).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = ROOT / "Dockerfile"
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
    "LLM setup and trade-offs",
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


def _stages(dockerfile: str) -> dict[str, list[tuple[str, str]]]:
    """Stage name -> its instructions (FROM line included); ARG defaults are substituted."""
    instructions = _instructions(dockerfile)
    args = dict(a.split("=", 1) for kw, a in instructions if kw == "ARG" and "=" in a)
    stages: dict[str, list[tuple[str, str]]] = {}
    current: list[tuple[str, str]] = []
    for kw, rest in instructions:
        if kw == "FROM":
            rest = re.sub(r"\$\{(\w+)\}", lambda m: args.get(m.group(1), m.group(0)), rest)
            match = re.match(r"(\S+)(?:\s+AS\s+(\S+))?", rest, re.I)
            assert match, rest
            current = stages.setdefault(match.group(2) or match.group(1), [])
        current.append((kw, rest))
    return stages


def _chain(stages: dict[str, list[tuple[str, str]]], name: str) -> list[tuple[str, str]]:
    """The instructions of ``name`` and of every stage it is built FROM, base first."""
    own = stages[name]
    parent = own[0][1].split()[0]
    return (_chain(stages, parent) if parent in stages else [own[0]]) + own[1:]


def _image(stages: dict[str, list[tuple[str, str]]], name: str) -> list[tuple[str, str]]:
    """``_chain`` plus the chains of every stage the image copies from (``COPY --from=<stage>``)."""
    instructions = _chain(stages, name)
    copied_from = re.findall(r"--from=(\S+)", _args(instructions, "COPY"))
    for stage in dict.fromkeys(s for s in copied_from if s in stages):
        instructions += _image(stages, stage)
    return instructions


def _args(instructions: list[tuple[str, str]], keyword: str) -> str:
    return " ".join(args for kw, args in instructions if kw == keyword)


# --- Dockerfile (USR-003-03/AC-1) -------------------------------------------


def test_dockerfile_has_an_ingest_api_and_ui_target_on_python_313_slim():
    stages = _stages(_text(DOCKERFILE))
    for target in ("ingest", "api", "ui"):
        assert target in stages, f"Dockerfile has no `{target}` target"
        base = _chain(stages, target)[0][1]
        assert base.startswith("python:3.13-slim"), f"{target} is not built on python:3.13-slim"
    assert list(stages)[-1] == "ui", "plain `docker build .` must give the ui image"


def test_dockerfile_installs_from_the_lockfile_with_uv():
    dockerfile = _text(DOCKERFILE)
    stages = _stages(dockerfile)
    assert "uv.lock" in _args(_instructions(dockerfile), "COPY")
    assert "pip install" not in dockerfile
    for target, packages in {
        "ingest": ("govassist-ingest",),
        "api": ("govassist-api",),
        "ui": ("govassist-ui",),
    }.items():
        runs = _args(_image(stages, target), "RUN")
        assert "uv sync --frozen --no-dev" in runs, f"{target} does not install from uv.lock"
        for package in packages:
            assert f"--package {package}" in runs, f"{target} does not install {package}"


def _copy_sources(instructions: list[tuple[str, str]]) -> list[str]:
    """Every source path of the COPY instructions (flags and destinations dropped)."""
    sources = []
    for kw, args in instructions:
        if kw == "COPY":
            tokens = [t for t in args.split() if not t.startswith("--")]
            sources += tokens[:-1]
    return sources


def test_dockerfile_ui_image_holds_no_backend():
    ui = _image(_stages(_text(DOCKERFILE)), "ui")
    runs = _args(ui, "RUN")
    assert "govassist-api" not in runs and "SentenceTransformer" not in runs
    for source in _copy_sources(ui):
        assert not source.startswith(("packages/core/", "packages/ingest/", "packages/api/", "data/")) or (
            source.endswith("pyproject.toml")  # the workspace manifests, for uv to resolve the lock
        ), f"the ui image copies {source}"


def test_dockerfile_bakes_the_embedding_model_at_build_time():
    stages = _stages(_text(DOCKERFILE))
    for target in ("ingest", "api"):
        runs = _args(_image(stages, target), "RUN")
        assert "all-MiniLM-L6-v2" in runs and "SentenceTransformer" in runs


def test_dockerfile_targets_copy_what_they_run_and_start_it():
    stages = _stages(_text(DOCKERFILE))

    ingest = _image(stages, "ingest")
    assert "data/" in _args(ingest, "COPY") and "packages/ingest/" in _args(ingest, "COPY")
    assert "govassist.ingest" in _args(ingest, "CMD")

    api = _image(stages, "api")
    assert "packages/api/" in _args(api, "COPY")
    assert "8000" in _args(api, "EXPOSE")
    assert "uvicorn" in _args(api, "CMD") and "govassist.api.server:app" in _args(api, "CMD")

    ui = _image(stages, "ui")
    assert "packages/ui/" in _args(ui, "COPY") and ".streamlit" in _args(ui, "COPY")
    assert "8501" in _args(ui, "EXPOSE")
    cmd = _args(ui, "CMD")
    assert "govassist-ui" in cmd and "8501" in cmd and "0.0.0.0" in cmd


def test_dockerfile_defaults_ollama_to_the_stack_service():
    envs = _args(_chain(_stages(_text(DOCKERFILE)), "api"), "ENV")
    assert re.search(r"OLLAMA_BASE_URL[= ]\"?http://ollama:11434", envs)


def test_dockerignore_keeps_local_state_out_of_the_image():
    entries = {line.strip().rstrip("/") for line in _text(DOCKERIGNORE).splitlines()}
    for entry in (".chroma", ".git", ".venv", "__pycache__", ".pytest_cache"):
        assert entry in entries or f"**/{entry}" in entries, f".dockerignore misses {entry}"


# --- docker-compose.yml: ingest job -> api -> ui ------------------------------


def _compose() -> dict:
    return yaml.safe_load(_text(COMPOSE))


def test_compose_builds_each_service_from_its_target():
    services = _compose()["services"]
    for name in ("ingest", "api", "ui"):
        build = services[name]["build"]
        assert build["context"] == "." and build["target"] == name


def test_compose_starts_every_service_without_a_profile():
    services = _compose()["services"]
    assert {"ingest", "api", "ui", "ollama", "ollama-pull"} <= set(services)
    for name, service in services.items():
        assert not service.get("profiles"), f"{name} must start without any profile"


def test_compose_runs_ingestion_before_the_api_on_a_shared_index_volume():
    services = _compose()["services"]
    assert services["ingest"].get("restart") == "no", "ingest is a one-shot job"
    depends = services["api"]["depends_on"]
    assert depends["ingest"]["condition"] == "service_completed_successfully"
    mounts = {name: [str(v) for v in services[name]["volumes"]] for name in ("ingest", "api")}
    assert any(v.startswith("chroma_data:/app/.chroma") for v in mounts["ingest"])
    assert any(v.startswith("chroma_data:/app/.chroma") for v in mounts["api"])


def test_compose_serves_the_ui_on_8501_against_the_api():
    services = _compose()["services"]
    ui = services["ui"]
    assert any(str(p).startswith("8501:8501") for p in ui["ports"])
    assert ui["environment"]["GOVASSIST_API_URL"] == "http://api:8000"
    assert ui["depends_on"]["api"]["condition"] == "service_healthy"
    # The healthcheck lives in the api image, so compose and plain `docker run` share it.
    assert "/health" in _args(_chain(_stages(_text(DOCKERFILE)), "api"), "HEALTHCHECK")
    assert not services["api"].get("ports"), "the API stays on the compose network"


def test_compose_api_uses_only_the_stack_ollama_once_the_model_is_pulled():
    services = _compose()["services"]
    api = services["api"]
    assert api["environment"]["OLLAMA_BASE_URL"] == "http://ollama:11434"
    assert "extra_hosts" not in api, "the API must not reach an Ollama outside the stack"
    assert api["depends_on"]["ollama-pull"]["condition"] == "service_completed_successfully"
    assert services["ollama-pull"]["depends_on"]["ollama"]["condition"] == "service_healthy"


# --- README (USR-003-03/AC-3, USR-001-03/AC-3) ------------------------------


def test_readme_has_every_required_section():
    headings = list(_readme_sections(_text(README)))
    for title in README_SECTIONS:
        found = any(h.lower().startswith(title.lower()) for h in headings)
        assert found, f"README misses '## {title}'"


def test_readme_architecture_embeds_the_workflow_diagram_and_rag_contract():
    readme = _text(README)
    # A subprocess, so this test does not leave govassist.api.workflow imported for the
    # RAG subgraph's "standalone, no workflow module" test.
    mermaid = subprocess.run(
        [sys.executable, "-c", "from govassist.api import workflow; print(workflow.export_mermaid())"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    ).stdout

    assert "```mermaid" in _section(readme, "Architecture")
    assert mermaid.strip() in readme, "README diagram is not export_mermaid()'s output"
    architecture = _section(readme, "Architecture")
    contract = ("rag_graph", "question", "documents", "rewrites_used", "steps", "no_relevant_sources")
    for key in contract:
        assert key in architecture, f"RAG subgraph contract misses {key}"
    assert "check_compliance" in architecture


def test_readme_run_guide_has_docker_and_local_commands():
    run = _section(_text(README), "Run")
    for command in (
        "docker compose up -d --build",
        "docker compose run --rm ingest",
        "uv sync",
        "uv run python -m govassist.ingest",
        "uv run uvicorn govassist.api.server:app",
        "uv run govassist-ui",
        "uv run pytest -q",
    ):
        assert command in run, f"Run section misses `{command}`"
    assert "pip install" not in run


def test_readme_llm_section_explains_install_and_trade_offs():
    llm = _section(_text(README), "LLM setup and trade-offs")
    assert "ollama pull llama3.2:3b" in llm
    assert "OLLAMA_BASE_URL" in llm
    lowered = llm.lower()
    assert "latency" in lowered and "quality" in lowered


def test_readme_evaluation_numbers_match_the_committed_results():
    results = _text(ROOT / "eval" / "results.md")
    overall = re.search(r"\*\*Overall score: ([0-9.]+)\*\*", results).group(1)
    section = _section(_text(README), "Evaluation results")
    assert overall in section
    assert "eval/results.md" in section
    assert "llama3.2:3b" in section, "README must say which model produced the numbers"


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
    assert "demo.png" in script  # the fallback if the model is not ready
