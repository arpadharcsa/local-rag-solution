# Data integration

`python -m govassist.ingest` brings the vector index up to date with `data/kb/`. In compose the `ingest`
job runs before the API on every `docker compose up`; in a running stack, use
`docker compose run --rm ingest`.

![](embed:Ingestion)

## Stages

`govassist.ingest.pipeline.run` is the process, written against small ports only.
`govassist.ingest.pipeline.ingest` is the composition root that picks the implementations.

| Stage | Seam | Default implementation |
|---|---|---|
| open | `VectorIndex` (`govassist.core.vector_index`) | `ChromaIndex`, picked by `govassist.core.store.open_vector_index` |
| discover, read | `DocumentSource` (`sources`) | `LocalFolderSource`: every file under `data/kb` |
| load | `LOADERS` per suffix (`loaders`) | `.md`, `.markdown`, `.txt` as text; `.pdf` via pypdf (PDF title as `#`, one `##` section per page) |
| prepare | `prepare_document` (`documents`, `markdown`) | front matter, Markdown cleaning, metadata `{source, doc_type, title, path}` |
| chunk | `Chunker` (`chunking`) | `MarkdownSectionChunker`: sections at the headings (`MarkdownHeaderTextSplitter`), then at most 800 characters with 80 overlap (`RecursiveCharacterTextSplitter`), each chunk prefixed with `<title> - <section>` |
| embed + write | LangChain `index()` + `SQLRecordManager` | `all-MiniLM-L6-v2`, batches of 64 |

![](embed:IngestionRun)

## Quality

- **Metadata the answer can cite.** Every chunk carries `source`, `doc_type` (`adr`, `runbook` or
  `policy`, from the front matter or the top folder), `title` and `section`. The workflow cites
  `file – section`, and the UI groups sources by doc type.
- **Heading-aware chunks.** A chunk never spans two sections, and its prefix tells the embedding model
  where the text comes from.
- **One bad file never stops a run.** An unreadable or empty file is skipped with a warning.

## Scalability

- **Incremental re-runs.** The record manager keeps a hash of every chunk. Only new chunks are embedded,
  and the chunks of changed and removed files are deleted (`cleanup="full"`).
- **Automatic rebuild when needed.** The index version (pipeline version, embedding model, chunker name and
  settings) is stored in the collection's metadata. A change to any of them rebuilds the index, as does
  `--full`.
- **Streaming.** Files are read and chunked lazily while earlier batches are embedded, so memory holds
  about one embedding batch, not the whole knowledge base.
- **Extension is one implementation plus one wiring line:**

| To add | Implement | Wire it in |
|---|---|---|
| a file format | a `bytes -> str` loader producing Markdown-like text | `LOADERS`, and the suffix in `config.KB_FILE_SUFFIXES` |
| a storage (object store, wiki export…) | `DocumentSource`: `paths()`, `read_bytes(path)` | `pipeline.ingest` |
| a chunking strategy | `Chunker`: `name`, `split(text, metadata)` | `pipeline.ingest` |
| a vector store | `VectorIndex`: `built_version`, `recreate`, `langchain_store`, `count`, `search` (cosine distances) | `store.open_vector_index` (ingestion and API alike) |

Each run logs its wiring (`Pipeline: source=…, chunker=…, index=…`) and ends with a summary:

- files per doc type;
- chunks added, unchanged and removed;
- seconds per stage (`open`, `discover`, `read`, `chunk`, `embed+write`, `total`).
