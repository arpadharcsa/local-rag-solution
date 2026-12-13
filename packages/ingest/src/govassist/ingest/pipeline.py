"""The ingestion process: bring the vector index up to date with the knowledge base.

:func:`run` is the process, written against the ports only; :func:`ingest` is the
composition root that picks the implementations (folder source, heading-aware chunker,
the vector store of :func:`govassist.core.store.open_vector_index`).

Stages (each timed, plus the ``total``: :attr:`IngestSummary.seconds`):

1. **open**: open the index and the embedding model; rebuild the index when asked to, when
   it does not exist, or when it was built by another pipeline version, embedding model or
   chunker (:func:`index_version`).
2. **discover**: list the source's files; a file without a loader is ignored.
3. **read**: source bytes -> Markdown-like text (:mod:`.loaders`).
4. **chunk**: front matter, cleaning, metadata (:mod:`.documents`), then the chunker.
5. **embed_write**: LangChain's indexing API (``langchain_core.indexing.index``) with a record
   manager that keeps a hash of every chunk it wrote: an unchanged chunk is not embedded
   again, a new one is, and every chunk this run did not produce (a removed, changed,
   unreadable or empty file's) is deleted.

Stages 3-5 are one stream: files are read and chunked while earlier batches are embedded, so
memory holds about one batch (``config.EMBED_BATCH_SIZE``), not the whole knowledge base.
A file that cannot be read, or has nothing left after cleaning, is skipped with a WARNING,
so one bad file never stops the ingestion.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from langchain_classic.indexes import SQLRecordManager
from langchain_core.indexing import index

from govassist.core import config, store, timing

from .chunking import Chunker, MarkdownSectionChunker
from .documents import prepare_document
from .loaders import Loader, loader_for
from .sources import DocumentSource, LocalFolderSource

if TYPE_CHECKING:
    from langchain_core.documents import Document
    from langchain_core.indexing import RecordManager

    from govassist.core.vector_index import VectorIndex

logger = logging.getLogger(__name__)

# Bump when the cleaning or the metadata changes in a way that needs every file re-chunked
# (a chunker change is covered by its name).
PIPELINE_VERSION = 3
RECORDS_FILE = "records.sqlite"  # the record manager's database, inside the index folder
# Kept as it was when Chroma was the only store: a new namespace would orphan the existing records.
RECORDS_NAMESPACE = f"chroma/{config.COLLECTION_NAME}"


@dataclass
class IngestSummary:
    """What one :func:`run` did. ``documents``, ``skipped`` and ``per_type`` count files, the rest chunks."""

    documents: int = 0  # files in the index after the run
    skipped: int = 0  # unreadable or empty files
    per_type: dict[str, int] = field(default_factory=dict)  # doc_type -> indexed files
    chunks: int = 0  # chunks in the index after the run
    added: int = 0  # chunks embedded and written by this run
    unchanged: int = 0  # chunks already in the index (not embedded again)
    removed: int = 0  # chunks of removed, changed or now unreadable files
    rebuilt: bool = False  # the index was built from scratch
    seconds: dict[str, float] = field(default_factory=dict)  # stage -> wall-clock seconds (STAGES)


STAGES = ("open", "discover", "read", "chunk", "embed_write", "total")


def index_version(chunker: Chunker) -> str:
    """Identifies how chunks are produced; an index built differently is rebuilt."""
    return f"pipeline={PIPELINE_VERSION};model={config.EMBEDDING_MODEL};chunker={chunker.name}"


# --- Composition root -------------------------------------------------------------------
def ingest(kb_dir: Path | str | None = None, chroma_dir: Path | str | None = None, full: bool = False) -> IngestSummary:
    """Bring the index up to date with the knowledge-base folder (``full``: rebuild it).

    Swap an implementation here: another :class:`~.sources.DocumentSource` or
    :class:`~.chunking.Chunker`; the vector store is picked by ``store.open_vector_index``.
    """
    settings = config.get_settings()
    index_dir = Path(chroma_dir or settings.chroma_dir)
    index_dir.mkdir(parents=True, exist_ok=True)  # the record manager's database lives there
    source = LocalFolderSource(Path(kb_dir or settings.kb_dir))
    chunker = MarkdownSectionChunker()
    vector_index = store.open_vector_index(index_dir)
    records = SQLRecordManager(RECORDS_NAMESPACE, db_url=f"sqlite:///{index_dir / RECORDS_FILE}")
    records.create_schema()
    logger.info("Pipeline: source=%r, chunker=%r, index=%r", source, chunker, vector_index)
    try:
        return run(source, chunker, vector_index, records, full=full)
    finally:
        records.engine.dispose()  # close the SQLite connections now, not at garbage collection


# --- The process --------------------------------------------------------------------------
def run(
    source: DocumentSource,
    chunker: Chunker,
    vector_index: VectorIndex,
    records: RecordManager,
    *,
    full: bool = False,
) -> IngestSummary:
    """Bring ``vector_index`` up to date with ``source`` (``full``: rebuild it) and report what was done."""
    summary = IngestSummary()
    with timing.use_accumulator() as accumulator:
        with timing.measure("ingest.total"):
            with timing.measure("ingest.open"):  # includes loading the embedding model
                summary.rebuilt = _prepare_index(vector_index, records, index_version(chunker), full)
                target = vector_index.langchain_store()
            with timing.measure("ingest.discover"):
                files = _discover(source)
            chunks = _chunk_stream(source, files, chunker, summary)
            with timing.measure("ingest.index"):
                result = index(
                    chunks,
                    records,
                    target,
                    cleanup="full",
                    source_id_key="path",
                    batch_size=config.EMBED_BATCH_SIZE,
                    key_encoder="sha256",
                )
            summary.chunks = vector_index.count()
        summary.seconds = _stage_seconds(accumulator.totals())
    summary.added = result["num_added"]
    summary.unchanged = result["num_skipped"]
    summary.removed = result["num_deleted"]
    logger.info(
        "Indexed %d files (%d skipped): %d chunks added, %d unchanged, %d removed; %d chunks in the index",
        summary.documents,
        summary.skipped,
        summary.added,
        summary.unchanged,
        summary.removed,
        summary.chunks,
    )
    return summary


def _prepare_index(vector_index: VectorIndex, records: RecordManager, version: str, full: bool) -> bool:
    """Recreate the index (and forget its records) when needed; True when it is built from scratch."""
    built_as = vector_index.built_version()
    if built_as is None:
        reason = "no index yet"
    elif full:
        reason = "full rebuild requested"
    elif built_as != version:
        reason = f"it was built as {built_as}"
    else:
        logger.info("Updating the index incrementally (%s)", version)
        return False
    logger.info("Rebuilding the index (%s) as %s", reason, version)
    vector_index.recreate(version)
    records.delete_keys(records.list_keys())  # they describe the chunks that were just dropped
    return True


def _discover(source: DocumentSource) -> list[tuple[str, Loader]]:
    """Every file of ``source`` that has a loader, with that loader."""
    files: list[tuple[str, Loader]] = []
    ignored = 0
    for path in source.paths():
        loader = loader_for(path)
        if loader is None:
            ignored += 1
            continue
        files.append((path, loader))
    logger.info("Discovered %d files to ingest (%d without a loader ignored)", len(files), ignored)
    return files


def _chunk_stream(
    source: DocumentSource, files: list[tuple[str, Loader]], chunker: Chunker, summary: IngestSummary
) -> Iterator[Document]:
    """The chunks of every file, produced lazily; counts indexed and skipped files into ``summary``."""
    for path, loader in files:
        chunks = _load(source, path, loader, chunker)
        if not chunks:
            summary.skipped += 1
            continue
        doc_type = chunks[0].metadata["doc_type"]
        summary.documents += 1
        summary.per_type[doc_type] = summary.per_type.get(doc_type, 0) + 1
        logger.debug("%s: %d chunks (%s)", path, len(chunks), doc_type)
        yield from chunks


def _load(source: DocumentSource, path: str, loader: Loader, chunker: Chunker) -> list[Document]:
    """The chunks of one file; empty when it is unreadable or has no text (WARNING logged)."""
    try:
        with timing.measure("ingest.read"):
            text = loader(source.read_bytes(path))
    except Exception as exc:  # noqa: BLE001 - OSError, UnicodeDecodeError, a corrupt PDF ...
        logger.warning("Skipping unreadable file %s: %s", path, exc)
        return []
    with timing.measure("ingest.chunk"):
        metadata, body = prepare_document(path, text)
        chunks = chunker.split(body, metadata)
    if not chunks:
        logger.warning("Skipping empty file %s", path)
    return chunks


def _stage_seconds(totals: dict[str, float]) -> dict[str, float]:
    """Seconds per stage in :data:`STAGES`.

    Reading and chunking run inside the ``index()`` call (the chunk stream is lazy), so
    embed + write is what is left of that call once they are taken out.
    """
    read = totals.get("ingest.read", 0.0)
    chunk = totals.get("ingest.chunk", 0.0)
    return {
        "open": totals.get("ingest.open", 0.0),
        "discover": totals.get("ingest.discover", 0.0),
        "read": read,
        "chunk": chunk,
        "embed_write": max(totals.get("ingest.index", 0.0) - read - chunk, 0.0),
        "total": totals.get("ingest.total", 0.0),
    }
