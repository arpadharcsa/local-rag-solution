"""Read side of the knowledge-base index: the embedding model, the Chroma client and search.

Shared by the ingestion pipeline (:mod:`govassist.ingest`), which writes the index, and the
backend (:mod:`govassist.api`), which queries it. The embedding model is LangChain's
``HuggingFaceEmbeddings`` and the index LangChain's ``Chroma`` vector store. Chunk metadata
contract: ``{source, doc_type (adr|runbook|policy), title, section}``, plus ``path``.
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
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings
    from numpy.typing import NDArray

INDEX_NOT_BUILT = "Knowledge-base index not found. Build it with: python -m govassist.ingest"


class IndexNotBuiltError(RuntimeError):
    """Raised by :func:`search` when the Chroma collection does not exist yet."""


class ChunkMetadata(TypedDict):
    """Metadata of one indexed chunk (written by :mod:`govassist.ingest`)."""

    source: str  # KB file name
    doc_type: str  # adr | runbook | policy
    title: str
    section: str
    path: str  # file path relative to the KB folder: the source id of the incremental update


class RetrievedChunk(TypedDict):
    """One search hit: the chunk text, its metadata and its cosine distance to the query."""

    text: str
    metadata: ChunkMetadata
    distance: float  # 0 = identical; lower is more similar


# Both are created lazily and shared by every thread (Streamlit sessions, load-test
# workers). Creating either one from two threads at once fails (Chroma raises
# KeyError / AttributeError / "Could not connect to tenant"), so creation is serialised
# behind one lock with a double check; the fast path after creation takes no lock.
_EMBEDDINGS: HuggingFaceEmbeddings | None = None
_CLIENTS: dict[str, ClientAPI] = {}
_INIT_LOCK = threading.RLock()


def get_embeddings() -> HuggingFaceEmbeddings:
    """Cached embedding model producing unit-length vectors (loaded once per process, thread-safe)."""
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        with _INIT_LOCK:
            if _EMBEDDINGS is None:
                from langchain_huggingface import HuggingFaceEmbeddings

                _EMBEDDINGS = HuggingFaceEmbeddings(
                    model=config.EMBEDDING_MODEL, encode_kwargs={"normalize_embeddings": True}
                )
    return _EMBEDDINGS


def embed(texts: list[str]) -> NDArray[np.float32]:
    """Unit-length embedding vectors of ``texts``, one row per text (so a dot product is the cosine)."""
    import numpy as np

    return np.asarray(get_embeddings().embed_documents(texts), dtype=np.float32)


def get_client(chroma_dir: Path | str | None = None) -> ClientAPI:
    """Cached Chroma ``PersistentClient`` per folder (thread-safe)."""
    path = str(chroma_dir or config.get_settings().chroma_dir)
    client = _CLIENTS.get(path)
    if client is None:
        with _INIT_LOCK:
            client = _CLIENTS.get(path)
            if client is None:
                import chromadb

                client = _CLIENTS[path] = chromadb.PersistentClient(path=path)
    return client


def vector_store(client: ClientAPI, collection_metadata: dict[str, str] | None = None) -> Chroma:
    """The knowledge-base collection as a LangChain vector store; created when it does not exist."""
    from langchain_chroma import Chroma

    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=get_embeddings(),
        client=client,
        collection_metadata=collection_metadata,
    )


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
    client = get_client(chroma_dir)
    if not _collection_exists(client):
        raise IndexNotBuiltError(INDEX_NOT_BUILT)
    hits = vector_store(client).similarity_search_with_score(query, k=k, filter=where)
    return [
        RetrievedChunk(text=doc.page_content, metadata=cast(ChunkMetadata, doc.metadata), distance=float(distance))
        for doc, distance in hits
    ]


def collection_metadata(client: ClientAPI) -> dict[str, object] | None:
    """The knowledge-base collection's own metadata, or ``None`` when it has not been built yet."""
    from chromadb.errors import NotFoundError

    try:
        return dict(client.get_collection(config.COLLECTION_NAME).metadata or {})
    except NotFoundError:
        return None


def _collection_exists(client: ClientAPI) -> bool:
    return collection_metadata(client) is not None


def index_exists(chroma_dir: Path | str | None = None) -> bool:
    """True when the knowledge-base index has been built in ``chroma_dir``."""
    return _collection_exists(get_client(chroma_dir))
