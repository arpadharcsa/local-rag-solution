"""Incremental ingestion: bring the index up to date with the knowledge-base folder.

LangChain's indexing API (``langchain_core.indexing.index``) does the bookkeeping: a record
manager (SQLite, next to the Chroma files) keeps a hash of every chunk it wrote, so an
unchanged chunk is not embedded again, a changed file's new chunks are added, and every
chunk this run did not produce (a removed, changed, unreadable or empty file's) is deleted.

A change to the embedding model or the chunking settings (:func:`index_version`) rebuilds
the whole index, as ``--full`` does.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from langchain_classic.indexes import SQLRecordManager
from langchain_core.indexing import index

from govassist.core import config
from govassist.core.store import collection_metadata, get_client, vector_store

from .documents import kb_files, load_document

if TYPE_CHECKING:
    from langchain_chroma import Chroma
    from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# Bump when the chunking or cleaning changes in a way that needs every file re-chunked.
PIPELINE_VERSION = 3
RECORDS_FILE = "records.sqlite"  # the record manager's database, inside the Chroma folder


@dataclass
class IngestSummary:
    """What one :func:`ingest` run did. ``documents``, ``skipped`` and ``per_type`` count files, the rest chunks."""

    documents: int = 0  # files in the index after the run
    skipped: int = 0  # unreadable or empty files
    per_type: dict[str, int] = field(default_factory=dict)  # doc_type -> indexed files
    chunks: int = 0  # chunks in the index after the run
    added: int = 0  # chunks embedded and written by this run
    unchanged: int = 0  # chunks already in the index (not embedded again)
    removed: int = 0  # chunks of removed, changed or now unreadable files
    rebuilt: bool = False  # the index was built from scratch


def index_version() -> str:
    """Identifies how chunks are produced; an index built differently is rebuilt."""
    return (
        f"pipeline={PIPELINE_VERSION};model={config.EMBEDDING_MODEL};"
        f"chunk={config.CHUNK_MAX_CHARS};overlap={config.CHUNK_OVERLAP_CHARS}"
    )


def ingest(kb_dir: Path | str | None = None, chroma_dir: Path | str | None = None, full: bool = False) -> IngestSummary:
    """Bring the index up to date with the knowledge base (``full``: rebuild it)."""
    settings = config.get_settings()
    kb_root = Path(kb_dir or settings.kb_dir)
    chroma_path = Path(chroma_dir or settings.chroma_dir)

    summary = IngestSummary()
    chunks: list[Document] = []
    per_type: Counter[str] = Counter()
    for path in kb_files(kb_root):
        file_chunks = load_document(path, kb_root)
        if file_chunks is None:
            summary.skipped += 1
            continue
        chunks += file_chunks
        per_type[file_chunks[0].metadata["doc_type"]] += 1
    summary.documents = per_type.total()
    summary.per_type = dict(per_type)

    store, records, summary.rebuilt = _open_index(chroma_path, rebuild=full)
    try:
        result = index(
            chunks,
            records,
            store,
            cleanup="full",
            source_id_key="path",
            batch_size=config.EMBED_BATCH_SIZE,
            key_encoder="sha256",
        )
    finally:
        records.engine.dispose()  # close the SQLite connections now, not at garbage collection
    summary.added = result["num_added"]
    summary.unchanged = result["num_skipped"]
    summary.removed = result["num_deleted"]
    summary.chunks = get_client(chroma_path).get_collection(config.COLLECTION_NAME).count()
    return summary


def _open_index(chroma_dir: Path, rebuild: bool) -> tuple[Chroma, SQLRecordManager, bool]:
    """The vector store and record manager to update, and whether the index is built from scratch.

    It is rebuilt when asked to, when it does not exist yet, and when it was built by another
    pipeline version, embedding model or chunk setting (see :func:`index_version`).
    """
    client = get_client(chroma_dir)
    built_as = collection_metadata(client)
    if built_as is not None and built_as.get("index_version") != index_version() and not rebuild:
        logger.info("Index was built differently (%s): rebuilding it", built_as.get("index_version"))
        rebuild = True
    if built_as is not None and rebuild:
        client.delete_collection(config.COLLECTION_NAME)
    store = vector_store(client, {"hnsw:space": "cosine", "index_version": index_version()})

    records = SQLRecordManager(f"chroma/{config.COLLECTION_NAME}", db_url=f"sqlite:///{chroma_dir / RECORDS_FILE}")
    records.create_schema()
    rebuilt = rebuild or built_as is None
    if rebuilt:  # the records describe the collection that was just dropped (or a lost one)
        records.delete_keys(records.list_keys())
    return store, records, rebuilt
