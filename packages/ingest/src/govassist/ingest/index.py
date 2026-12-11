"""The write side of the Chroma index: open (or rebuild) the collection, add and delete a file's chunks.

Every chunk records its file's ``path`` and ``file_hash``, so the index knows which files
it holds and which version of each. Querying the index lives in :mod:`govassist.core.store`.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, NamedTuple

from govassist.core import config
from govassist.core.store import embed, find_collection

if TYPE_CHECKING:
    from chromadb.api import ClientAPI
    from chromadb.api.models.Collection import Collection

    from .chunking import Chunk

logger = logging.getLogger(__name__)

# Bump when the chunking or cleaning changes in a way that needs every file re-chunked.
PIPELINE_VERSION = 2


class IndexedFile(NamedTuple):
    """What the index knows about one file."""

    file_hash: str
    doc_type: str


def index_version() -> str:
    """Identifies how chunks are produced; an index built differently is rebuilt."""
    return (
        f"pipeline={PIPELINE_VERSION};model={config.EMBEDDING_MODEL};"
        f"chunk={config.CHUNK_MAX_CHARS};overlap={config.CHUNK_OVERLAP_CHARS}"
    )


def open_collection(client: ClientAPI, rebuild: bool) -> tuple[Collection, bool]:
    """The collection to update, and whether it is new (built from scratch).

    It is rebuilt when asked to, and when it was built by another pipeline version,
    embedding model or chunk setting (see :func:`index_version`).
    """
    existing = find_collection(client)
    if existing is not None and not rebuild:
        built_as = (existing.metadata or {}).get("index_version")
        if built_as == index_version():
            return existing, False
        logger.info("Index was built differently (%s): rebuilding it", built_as)
    if existing is not None:
        client.delete_collection(config.COLLECTION_NAME)
    metadata = {"hnsw:space": "cosine", "index_version": index_version()}
    return client.create_collection(config.COLLECTION_NAME, metadata=metadata), True


def indexed_files(collection: Collection) -> dict[str, IndexedFile]:
    """``path -> (file_hash, doc_type)`` of every file in the collection."""
    metadatas = collection.get(include=["metadatas"])["metadatas"] or []
    return {
        str(meta["path"]): IndexedFile(str(meta["file_hash"]), str(meta["doc_type"]))
        for meta in metadatas
        if meta and "path" in meta and "file_hash" in meta
    }


def add_chunks(collection: Collection, rel_path: str, digest: str, chunks: list[Chunk]) -> None:
    """Embed and store one file's chunks, in batches; ids are ``<path>::<chunk number>``."""
    for start in range(0, len(chunks), config.EMBED_BATCH_SIZE):
        batch = chunks[start : start + config.EMBED_BATCH_SIZE]
        texts = [chunk.text for chunk in batch]
        collection.add(
            ids=[f"{rel_path}::{number}" for number in range(start, start + len(batch))],
            documents=texts,
            embeddings=embed(texts),
            metadatas=[{**chunk.metadata, "path": rel_path, "file_hash": digest} for chunk in batch],
        )


def delete_file(collection: Collection, rel_path: str) -> None:
    """Remove every chunk of one file."""
    collection.delete(where={"path": rel_path})
