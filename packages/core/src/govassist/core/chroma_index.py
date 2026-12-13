"""Chroma adapter of the :class:`~govassist.core.vector_index.VectorIndex` port.

The index is one collection (``config.COLLECTION_NAME``) in a Chroma ``PersistentClient``
folder, using cosine space so the scores Chroma returns are already cosine distances. The
``index_version`` the index was built with is kept in the collection's own metadata.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from . import config
from .embeddings import get_embeddings
from .vector_index import INDEX_NOT_BUILT, ChunkMetadata, IndexNotBuiltError, RetrievedChunk

if TYPE_CHECKING:  # imported lazily at run time: both are slow to import
    from chromadb.api import ClientAPI
    from langchain_chroma import Chroma

_VERSION_KEY = "index_version"

# Shared by every thread. Creating a client for one folder from two threads at once fails
# (Chroma raises KeyError / AttributeError / "Could not connect to tenant"), so creation is
# serialised behind a lock with a double check; the fast path after creation takes no lock.
_CLIENTS: dict[str, ClientAPI] = {}
_LOCK = threading.Lock()


def get_client(index_dir: Path | str) -> ClientAPI:
    """Cached Chroma ``PersistentClient`` per folder (thread-safe)."""
    path = str(index_dir)
    client = _CLIENTS.get(path)
    if client is None:
        with _LOCK:
            client = _CLIENTS.get(path)
            if client is None:
                import chromadb

                client = _CLIENTS[path] = chromadb.PersistentClient(path=path)
    return client


@dataclass(frozen=True)
class ChromaIndex:
    """The knowledge-base collection in the Chroma folder ``index_dir``."""

    index_dir: Path

    def built_version(self) -> str | None:
        """The ``index_version`` in the collection's metadata, or ``None`` when there is no collection."""
        metadata = self._collection_metadata()
        if metadata is None:
            return None
        return str(metadata.get(_VERSION_KEY, ""))

    def recreate(self, version: str) -> None:
        """Drop the collection if it exists and create it empty, stamped with ``version``."""
        client = self._client()
        if self._collection_metadata() is not None:
            client.delete_collection(config.COLLECTION_NAME)
        client.create_collection(config.COLLECTION_NAME, metadata={"hnsw:space": "cosine", _VERSION_KEY: version})

    def langchain_store(self) -> Chroma:
        """The collection as a LangChain ``Chroma`` vector store."""
        from langchain_chroma import Chroma

        return Chroma(
            collection_name=config.COLLECTION_NAME, embedding_function=get_embeddings(), client=self._client()
        )

    def count(self) -> int:
        """Number of chunks in the collection."""
        return self._client().get_collection(config.COLLECTION_NAME).count()

    def search(self, query: str, k: int, where: dict[str, str] | None = None) -> list[RetrievedChunk]:
        """Top-``k`` chunks for ``query``, closest first; raises :class:`IndexNotBuiltError` without a collection."""
        if self._collection_metadata() is None:
            raise IndexNotBuiltError(INDEX_NOT_BUILT)
        hits = self.langchain_store().similarity_search_with_score(query, k=k, filter=where)
        return [
            RetrievedChunk(text=doc.page_content, metadata=cast(ChunkMetadata, doc.metadata), distance=float(distance))
            for doc, distance in hits
        ]

    def _client(self) -> ClientAPI:
        return get_client(self.index_dir)

    def _collection_metadata(self) -> dict[str, object] | None:
        from chromadb.errors import NotFoundError

        try:
            return dict(self._client().get_collection(config.COLLECTION_NAME).metadata or {})
        except NotFoundError:
            return None
