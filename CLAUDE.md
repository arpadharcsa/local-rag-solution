# CLAUDE.md

@.claude/software-factory.md

## Project

`pwc` (project_id `64b4cf26-34af-49af-9f47-d7ebb9ad1123`): Agentic RAG Engineering & AI Governance Assistant, a PoC demo.

## Conventions

- Stack: Python 3.11+, LangGraph/LangChain, Chroma, sentence-transformers, Streamlit, PyYAML, pytest.
- Layout: `govassist/{config,llm,ingest,timing,state,workflow}.py`, `govassist/rag/`, `govassist/compliance/`, `govassist/ui/`, `data/kb/`, `eval/`, `loadtest/`, `tests/`.
- Test: `pytest -q` (always `LLM_PROVIDER=dummy`, no network). Lint: `ruff check .`; types: `mypy`
  (config in `pyproject.toml`, tools in `requirements-dev.txt`, both run in CI). `ruff format` is not
  enforced: it would rewrite most files.
- Run: `python -m govassist.ingest`, then `streamlit run govassist/ui/app.py`.
- Branching: tasks use the execution plan's source and target branches; commits carry a `Task: EPIC-NNN#<n>` trailer.
