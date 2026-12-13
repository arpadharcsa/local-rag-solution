# Testing and code quality

## Tests

```bash
uv run pytest -q              # every test, no model and no network
uv run pytest -q tests/unit   # one kind
uv run pytest -q --cov        # with the coverage floor (90%), as in CI
```

Tests live in the root `tests/`, one folder per kind. Each test sits in the folder of the most real part
it uses.

| Folder | Checks | Real parts |
|---|---|---|
| `tests/unit/<package>/` | one module at a time (core, ingest, api, ui, benchmarks) | none: fakes for the index, the API and the LLM |
| `tests/integration/` | ingestion, the RAG subgraph, the HTTP API, the Streamlit page, the load-test script | Chroma and the embedding model, FastAPI `TestClient`, Streamlit `AppTest`, the `locust` command |
| `tests/e2e/` | the whole workflow on the sample knowledge base | everything except the LLM |
| `tests/packaging/` | Dockerfile, compose, `.env.example`, the README against the code and the committed results, this documentation (`test_docs.py`) | the repository files |

**The test double.** `tests/conftest.py` serves the test double `tests/support/dummy_llm.py` from
`get_llm()` in every test. It is a drop-in `BaseLLM` with deterministic, keyword-based answers per prompt
kind, and it validates its structured answers against the caller's schema, as the Ollama client does. This
keeps the whole suite offline and repeatable.

**Packaging tests catch drift between the docs and the code:**

- The README must embed `export_mermaid()`'s exact output.
- The README's evaluation and load-test numbers must match `reports/`.
- `.env.example` must list exactly the settings.
- This workspace must name every workflow and RAG node.
- Every relative link in the Markdown docs must resolve.

## Static checks and CI

- `uv run ruff check .`: lint, including docstring and annotation rules.
- `uv run ruff format --check .`: formatting.
- `uv run mypy`: strict on `govassist.*`.

`pre-commit install` runs them before each commit. `.github/workflows/ci.yml` runs the lint, format, type
check and the tests with the coverage floor on every push, and builds the three images (`docker compose
build`).
