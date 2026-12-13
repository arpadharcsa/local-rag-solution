# CLAUDE.md

## Project

Agentic RAG Engineering & AI Governance Assistant, a PoC demo.

## Conventions

- Stack: Python 3.13 (uv workspace), LangGraph/LangChain, Chroma, sentence-transformers, FastAPI,
  Streamlit, PyYAML, pytest, Locust,
  Ragas + MLflow (evaluation).
- Layout: uv workspace, members under `packages/` (namespace package `govassist`):
  `core/` (`govassist.core`: `config`, `timing`, `embeddings`, `vector_index` (port), `chroma_index` (adapter),
  `store` (factory + search)), `ingest/` (`govassist.ingest`: `sources`, `loaders`, `documents`, `markdown`, `chunking`,
  `pipeline`, `cli`),
  `api/` (`govassist.api`: `prompts/` (one `.md` system prompt per kind), `llm`, `state`, `tools/` (the LLM tools,
  one subpackage each: `knowledge_retrieval/`, `compliance/` with its rules and check), `workflow/`, `rag/`, `server`),
  `ui/` (`govassist.ui`: Streamlit page `app`, step `timeline`, HTTP `client`; imports no backend code). Each member has
  `src/govassist/<name>/`. Root: `data/kb/`, `data/rules/` (compliance rules), `tests/`, `benchmarks/` (`eval/`,
  `loadtest/`: need the real model, not pytest), `reports/` (`eval/`, `loadtest/`: committed benchmark results;
  `tests/`: gitignored JUnit + coverage), `docs/` (`architecture/`: Structurizr workspace `workspace.dsl` with
  `docs/` and `decisions/`; `hu/`: Hungarian requirements document).
- Tests live only in the root `tests/`, one folder per kind: `unit/<package>/` (one module, fakes only: no index,
  embedding model, server or subprocess), `integration/` (real Chroma + embeddings, FastAPI `TestClient`,
  Streamlit `AppTest`, subprocess), `e2e/` (whole workflow on the sample KB), `packaging/` (Dockerfile, compose,
  README, `docs/`). `tests/conftest.py` holds the shared fixtures, `tests/support/` the test double and constants. A new
  test goes in the folder of the most real part it uses.
- Dependencies: `uv add --package govassist-<member> <dep>` (dev tools: `uv add --dev`); commit `uv.lock`.
- Test: `uv run pytest -q` (one kind: `uv run pytest -q tests/unit`; `--cov` enforces the coverage floor;
  `tests/conftest.py` injects the test-double `tests/support/dummy_llm.py`, no network). Lint: `uv run ruff check .`;
  format: `uv run ruff format .`; types: `uv run mypy` (config in the root `pyproject.toml`, all run
  in CI; `pre-commit install` runs them before each commit).
- Run: `uv sync`, `uv run python -m govassist.ingest`, `uv run uvicorn govassist.api.server:app --port 8000`,
  then `uv run govassist-ui`. Benchmarks: `uv run python -m benchmarks.eval.run_eval` (`--ablation`; runs in `.mlflow/`),
  `uv run locust` (needs the API running; settings in `[tool.locust]`).
  Docker: `docker compose up -d --build` (ingest job -> api -> ui). Architecture docs: `docker compose --profile docs
  up -d structurizr` (http://localhost:8080); update `docs/architecture/` and `docs/hu/` when a module, node, setting
  or committed result changes.

## Engineering approach

Apply SOLID, KISS, YAGNI and Clean Code in every change. When the principles pull in different
directions, the simplest code that meets the task's acceptance criteria wins: this is a PoC.

**KISS**
- Prefer plain functions and data (dataclasses, `TypedDict`) to classes; add a class only when it holds state or
  implements an interface.
- Use the standard library and the stack above before adding a dependency or a layer of abstraction.
- No clever one-liners, metaprogramming or deep inheritance where a straightforward loop or `if` reads better.

**YAGNI**
- Build only what the current task and its acceptance criteria require. No speculative options, config flags,
  plugin hooks or "for later" parameters.
- Do not generalise until there is a second real use case (rule of three for extracting shared code).
- Delete dead code and unused parameters rather than keeping them "just in case"; git keeps the history.

**SOLID** (applied pragmatically, not ceremonially)
- *Single responsibility*: one reason to change per module, class and function. Keep retrieval (`rag/`),
  compliance checking (`tools/compliance/`), orchestration (`workflow/`) and presentation (`ui/`) apart; the UI
  holds no business logic.
- *Open/closed*: extend by adding an implementation (e.g. a new `BaseLLM` provider behind `get_llm()`), not by
  growing `if provider == ...` chains across the codebase.
- *Liskov substitution*: every implementation of an interface honours its contract; the test-double LLM
  (`tests/support/dummy_llm.py`) must be a drop-in for real providers, so tests stay meaningful.
- *Interface segregation*: keep interfaces small; a caller depends only on the methods it uses
  (`typing.Protocol` for narrow seams).
- *Dependency inversion*: pure logic takes what it works on as arguments (`check_compliance(workload, rules)`,
  `grade(llm, ...)`). The graph nodes reach each collaborator through one module-level seam (`get_llm()`,
  `search_tool`, `compliance_tool`, `get_settings()`) and depend on its interface (`BaseLLM`), not on a concrete
  class. Tests replace the seam, which is what keeps `pytest` offline. Full injection into the graph is a
  deliberate non-goal for this PoC (see README, "Design decisions").

**Clean Code**
- Intention-revealing names; no abbreviations beyond the domain's own (RAG, LLM, KB).
- Small functions that do one thing at one level of abstraction; prefer early returns to nested conditionals.
- Type hints on all public functions (mypy runs in CI); no `Any` without a reason.
- No magic numbers or strings: thresholds, model names and paths live in `config.py` or
  `data/rules/compliance-rules.yaml`.
- Fail loudly at boundaries with specific exceptions; never swallow errors silently.
- Comments explain *why*, not *what*; a docstring on every public module, class and function.
- No duplication: extract shared logic once it is truly the same concept, not merely similar-looking code.
- Leave code cleaner than you found it, but keep refactors inside the task's scope; report anything larger
  instead of doing it.
- Tests are code too: one behaviour per test, Arrange-Act-Assert, descriptive names, no network.
