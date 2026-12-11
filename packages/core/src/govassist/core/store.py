"""Read side of the knowledge-base index: the embedding model, the Chroma client and search.

Shared by the ingestion pipeline (:mod:`govassist.ingest`), which writes the index, and the
backend (:mod:`govassist.api`), which queries it. Chunk metadata contract:
``{source, doc_type (adr|runbook|policy), title, section}``, plus ``path`` and ``file_hash``.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

from . import config


class IndexNotBuiltError(RuntimeError):
    """Raised by :func:`search` when the Chroma collection does not exist yet."""


# Both are created lazily and shared by every thread (Streamlit sessions, load-test
# workers). Creating either one from two threads at once fails (Chroma raises
# KeyError / AttributeError / "Could not connect to tenant"), so creation is serialised
# behind one lock with a double check; the fast path after creation takes no lock.
_EMBEDDER = None
_CLIENTS: dict[str, object] = {}
_INIT_LOCK = threading.RLock()


def get_embedder():
    """Cached sentence-transformer (loaded once per process, thread-safe)."""
    global _EMBEDDER
    if _EMBEDDER is None:
        with _INIT_LOCK:
            if _EMBEDDER is None:
                from sentence_transformers import SentenceTransformer

                _EMBEDDER = SentenceTransformer(config.EMBEDDING_MODEL)
    return _EMBEDDER


def embed(texts: list[str]) -> list[list[float]]:
    vectors = get_embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return [list(map(float, v)) for v in vectors]


def get_client(chroma_dir: Path | str | None = None):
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


def search(query: str, k: int = config.TOP_K, chroma_dir: Path | str | None = None,
           where: dict | None = None) -> list[dict]:
    """Top-``k`` chunks for ``query``: ``[{text, metadata, distance}]``, best first.

    ``distance`` is the cosine distance (0 = identical); lower is more similar.
    ``where`` is an optional Chroma metadata filter, e.g. ``{"source": "x.md"}``.
    """
    client = get_client(chroma_dir)
    try:
        collection = client.get_collection(config.COLLECTION_NAME)
    except Exception as exc:  # noqa: BLE001
        raise IndexNotBuiltError(
            "Knowledge-base index not found. Build it with: python -m govassist.ingest"
        ) from exc
    count = collection.count()
    if count == 0:
        return []
    res = collection.query(query_embeddings=embed([query]), n_results=min(k, count), where=where or None)
    return [
        {"text": text, "metadata": dict(meta), "distance": float(dist)}
        for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True)
    ]


def index_exists(chroma_dir: Path | str | None = None) -> bool:
    try:
        get_client(chroma_dir).get_collection(config.COLLECTION_NAME)
        return True
    except Exception:  # noqa: BLE001
        return False
