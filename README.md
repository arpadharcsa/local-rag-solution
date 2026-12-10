# Agentic RAG Engineering & AI Governance Assistant (PoC)

A Python/LangGraph Agentic RAG assistant over a small Engineering, Architecture & AI Governance knowledge base (ADRs, runbooks, security/AI-governance policies). It decomposes complex questions into sub-tasks, researches each through a reusable RAG subgraph, runs a deterministic compliance-check tool and answers with sources. Built as a ten-minute stakeholder demo at $0 running cost (local Ollama LLM with a dummy fallback).

## Features

- EPIC-001: Knowledge Base Ingestion and RAG Subgraph
- EPIC-002: Agentic Workflow, Compliance Tool and Demo UI
- EPIC-003: Evaluation, Load Test and Reproducible Delivery

## Architecture

One Python package (`govassist/`), one deployable. A main LangGraph workflow (6 nodes) calls a separately compiled RAG subgraph (`retrieve` / `grade_documents` / `rewrite_query`) and a compliance tool. One LLM client (`ollama` or `dummy`). Chroma index persisted to `./.chroma`. Streamlit UI on port 8501.

```mermaid
flowchart LR
    User([User]) --> UI[Streamlit chat :8501]
    UI --> WF[Main workflow StateGraph]
    WF --> RAG[[RAG subgraph]]
    WF --> CC[Compliance tool + rules.yaml]
    RAG --> VS[(Chroma index)]
    RAG --> LLM[LLM client]
    WF --> LLM
    LLM --> Oll[Ollama localhost:11434]
    LLM -.fallback.-> Dummy[Dummy LLM]
    KB[/data/kb/*.md/] --> Ingest[ingest CLI] --> VS
```

## Tech stack

Python 3.11+, LangGraph/LangChain, `langchain-ollama`, Chroma, `sentence-transformers` (`all-MiniLM-L6-v2`), Streamlit, PyYAML, pytest.

## Getting started

- Install: `pip install -r requirements.txt`
- Build the index: `python -m govassist.ingest`
- Test: `pytest -q`
- Run the UI: `streamlit run govassist/ui/app.py` (TODO: added by EPIC-002)
- Docker: TODO (EPIC-003)

LLM mode is chosen with `LLM_PROVIDER=ollama|dummy` (see the LLM section once the README is completed by EPIC-003).

## RAG subgraph contract

`govassist.rag.graph.rag_graph` is a standalone compiled LangGraph (`retrieve` -> `grade_documents` -> `rewrite_query` loop, max 2 rewrites, top-k 4).

- **Input:** `{"question": str}` only.
- **Output:** `documents` (relevant chunks: `text`, `metadata{source, doc_type, title, section}`, `distance`), `rewrites_used` (0-2), `steps` (`[{name, detail}]`), `no_relevant_sources` (bool; when true `documents` is empty).
- Try it: `python -m govassist.rag.graph "Which region may we host customer data in?"` (build the index first with `python -m govassist.ingest`; set `LLM_PROVIDER=dummy` to skip Ollama).

## Specification

Stories, designs and plans live in the software factory project `pwc` and are read through the `software-factory` MCP server (see `INTEGRATION.md`).
