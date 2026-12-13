# GovAssist documentation

| Folder / file | Language | Content |
|---|---|---|
| [architecture/workspace.dsl](architecture/workspace.dsl) | Structurizr DSL | The C4 model and every view (12 diagrams) |
| [architecture/docs/](architecture/docs/) | English | Ten documentation sections shown next to the diagrams |
| [architecture/decisions/](architecture/decisions/) | English | 12 architecture decision records (adr-tools format) |
| [hu/README.md](hu/README.md) | Hungarian | The task brief's requirements one by one: how each is met and where to find it |

The repository [README](../README.md) is the run guide and holds the full benchmark tables. The committed
benchmark results are in [reports/](../reports/).

## Viewing the architecture

The workspace runs in the [Structurizr](https://docs.structurizr.com) viewer, the `local` command of the
`structurizr/structurizr` image. It is a compose service under the `docs` profile, so it is not part of
the application stack:

```bash
docker compose --profile docs up -d structurizr     # http://localhost:8080
docker compose stop structurizr
```

The viewer reads `architecture/` from the working tree and parses `workspace.dsl` again on every page
reload, so an edit shows after a refresh. It writes `workspace.json` and `.structurizr/` next to the DSL;
both are gitignored. It listens on `127.0.0.1` only, because it has no authentication.

Without compose:

```bash
docker run --rm -p 127.0.0.1:8080:8080 -v "$PWD/docs/architecture:/usr/local/structurizr" \
  structurizr/structurizr local
```

To check the DSL without starting the viewer:

```bash
docker run --rm -v "$PWD/docs/architecture:/usr/local/structurizr:ro" structurizr/structurizr \
  validate -workspace /usr/local/structurizr/workspace.dsl
```

| View | Kind | Shows |
|---|---|---|
| `SystemContext` | System context | Engineer and Maintainer around GovAssist |
| `Containers` | Container | UI, API, ingestion job, vector index, knowledge base, Ollama, benchmarks, MLflow |
| `ApiWorkflow` | Component | The 8 workflow nodes and what each one uses |
| `ApiRagAndTools` | Component | The RAG subgraph, the two tools, the LLM client, the vector store access |
| `Ingestion` | Component | The ingestion stages and their seams |
| `Frontend` | Component | The Streamlit page, its timeline and HTTP client |
| `AskQuestion` | Dynamic | One question from the browser to the streamed answer |
| `WorkflowRun` | Dynamic | The node order of one workflow run |
| `RagSubgraphRun` | Dynamic | One RAG subgraph run for one sub-task |
| `IngestionRun` | Dynamic | One ingestion run |
| `DeploymentCompose` | Deployment | The compose services, volumes and ports |
| `DeploymentLocal` | Deployment | The same containers as uv processes, with a native Ollama |

## Keeping it current

Element names in the model match module and node names, so a search in the repository finds the code
behind each box. When a node, module, setting or committed result changes, update `workspace.dsl`, the
affected section in `architecture/docs/` and the Hungarian document. `tests/packaging/test_docs.py`
checks two things:

- every node of the main workflow and of the RAG subgraph is named in the workspace;
- every relative link in the Markdown docs resolves.
