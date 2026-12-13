"""The knowledge-base index as the rest of the code base sees it: the store factory and search.

:func:`open_vector_index` is the composition point of the vector store: the one line that
names the concrete adapter (:class:`~govassist.core.chroma_index.ChromaIndex`). Everything
else, the ingestion pipeline (:mod:`govassist.ingest`) writing the index and the backend
(:mod:`govassist.api`) searching it, depends on the
:class:`~govassist.core.vector_index.VectorIndex` port only.

Chunk metadata contract: ``{source, doc_type (adr|runbook|policy), title, section}``, plus ``path``.
"""

from __future__ import annotations

import time
from pathlib import Path

from . import config
from .chroma_index import ChromaIndex
from .embeddings import embed, get_embeddings
from .vector_index import INDEX_NOT_BUILT, ChunkMetadata, IndexNotBuiltError, RetrievedChunk, VectorIndex

__all__ = [
    "INDEX_NOT_BUILT",
    "ChunkMetadata",
    "IndexNotBuiltError",
    "RetrievedChunk",
    "VectorIndex",
    "embed",
    "get_embeddings",
    "index_exists",
    "open_vector_index",
    "search",
    "warm_up",
]


def open_vector_index(index_dir: Path | str | None = None) -> VectorIndex:
    """The knowledge-base index in ``index_dir`` (default: the ``chroma_dir`` setting).

    Swap the vector store here: return another :class:`VectorIndex` implementation.
    """
    return ChromaIndex(Path(index_dir or config.get_settings().chroma_dir))


def search(
    query: str, k: int = config.TOP_K, chroma_dir: Path | str | None = None, where: dict[str, str] | None = None
) -> list[RetrievedChunk]:
    """Top-``k`` chunks for ``query``, best first.

    ``where`` is an optional metadata filter, e.g. ``{"source": "x.md"}``.
    Raises :class:`IndexNotBuiltError` when the index has not been built.
    """
    return open_vector_index(chroma_dir).search(query, k=k, where=where)


def index_exists(chroma_dir: Path | str | None = None) -> bool:
    """True when the knowledge-base index has been built in ``chroma_dir``."""
    return open_vector_index(chroma_dir).built_version() is not None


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
