"""Read side of the knowledge-base index: the embedding model, the Chroma client and search.

Shared by the ingestion pipeline (:mod:`govassist.ingest`), which writes the index, and the
backend (:mod:`govassist.api`), which queries it. Chunk metadata contract:
``{source, doc_type (adr|runbook|policy), title, section}``, plus ``path`` and ``file_hash``.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

from . import config

if TYPE_CHECKING:  # imported lazily at run time: both are slow to import
    import numpy as np
    from chromadb.api import ClientAPI
    from chromadb.api.models.Collection import Collection
    from numpy.typing import NDArray
    from sentence_transformers import SentenceTransformer

INDEX_NOT_BUILT = "Knowledge-base index not found. Build it with: python -m govassist.ingest"


class IndexNotBuiltError(RuntimeError):
    """Raised by :func:`search` when the Chroma collection does not exist yet."""


class ChunkMetadata(TypedDict):
    """Metadata of one indexed chunk (written by :mod:`govassist.ingest`)."""

    source: str  # KB file name
    doc_type: str  # adr | runbook | policy
    title: str
    section: str
    path: str  # file path relative to the KB folder
    file_hash: str  # sha256 of the file, for the incremental update


class RetrievedChunk(TypedDict):
    """One search hit: the chunk text, its metadata and its cosine distance to the query."""

    text: str
    metadata: ChunkMetadata
    distance: float  # 0 = identical; lower is more similar


# Both are created lazily and shared by every thread (Streamlit sessions, load-test
# workers). Creating either one from two threads at once fails (Chroma raises
# KeyError / AttributeError / "Could not connect to tenant"), so creation is serialised
# behind one lock with a double check; the fast path after creation takes no lock.
_EMBEDDER: SentenceTransformer | None = None
_CLIENTS: dict[str, ClientAPI] = {}
_INIT_LOCK = threading.RLock()


def get_embedder() -> SentenceTransformer:
    """Cached sentence-transformer (loaded once per process, thread-safe)."""
    global _EMBEDDER
    if _EMBEDDER is None:
        with _INIT_LOCK:
            if _EMBEDDER is None:
                from sentence_transformers import SentenceTransformer

                _EMBEDDER = SentenceTransformer(config.EMBEDDING_MODEL)
    return _EMBEDDER


def embed(texts: list[str]) -> NDArray[np.float32]:
    """Unit-length embedding vectors of ``texts``, one row per text (so a dot product is the cosine)."""
    vectors = get_embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
    return cast("NDArray[np.float32]", vectors)


def get_client(chroma_dir: Path | str | None = None) -> ClientAPI:
    """Cached Chroma ``PersistentClient`` per folder (thread-safe)."""
    path = str(chroma_dir or config.chroma_dir())
    client = _CLIENTS.get(path)
    if client is None:
        with _INIT_LOCK:
            client = _CLIENTS.get(path)
            if client is None:
                import chromadb

                client = _CLIENTS[path] = chromadb.PersistentClient(path=path)
    return client


def reset_caches() -> None:
    """Forget cached Chroma clients (tests that switch index folders call this)."""
    with _INIT_LOCK:
        _CLIENTS.clear()


def warm_up(chroma_dir: Path | str | None = None) -> float:
    """Load the embedding model and open the index before serving; returns the seconds taken.

    Moves the one-off cold start (model load, first encode, index open) out of the first
    queries. When the index is not built yet only the model is loaded (no error).
    """
    start = time.perf_counter()
    embed(["warm-up"])
    if index_exists(chroma_dir):
        search("warm-up", k=1, chroma_dir=chroma_dir)
    return time.perf_counter() - start


def search(
    query: str, k: int = config.TOP_K, chroma_dir: Path | str | None = None, where: dict[str, str] | None = None
) -> list[RetrievedChunk]:
    """Top-``k`` chunks for ``query``, best first.

    ``where`` is an optional Chroma metadata filter, e.g. ``{"source": "x.md"}``.
    Raises :class:`IndexNotBuiltError` when the index has not been built.
    """
    collection = find_collection(get_client(chroma_dir))
    if collection is None:
        raise IndexNotBuiltError(INDEX_NOT_BUILT)
    count = collection.count()
    if count == 0:
        return []
    result = collection.query(
        query_embeddings=embed([query])[0],
        n_results=min(k, count),
        where=dict(where) if where else None,
        include=["documents", "metadatas", "distances"],
    )
    texts, metadatas, distances = result["documents"], result["metadatas"], result["distances"]
    if texts is None or metadatas is None or distances is None:
        raise RuntimeError("Chroma returned a query result without documents, metadatas or distances")
    return [
        RetrievedChunk(text=text, metadata=cast(ChunkMetadata, dict(meta)), distance=float(distance))
        for text, meta, distance in zip(texts[0], metadatas[0], distances[0], strict=True)
    ]


def find_collection(client: ClientAPI) -> Collection | None:
    """The knowledge-base collection, or ``None`` when it has not been built yet."""
    from chromadb.errors import NotFoundError

    try:
        return client.get_collection(config.COLLECTION_NAME)
    except NotFoundError:
        return None


def index_exists(chroma_dir: Path | str | None = None) -> bool:
    """True when the knowledge-base index has been built in ``chroma_dir``."""
    return find_collection(get_client(chroma_dir)) is not None
