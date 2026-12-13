"""The vector-index port: what the rest of the code base needs from a vector store.

The ingestion pipeline writes through it and the backend searches through it; neither names
a concrete store. :func:`govassist.core.store.open_vector_index` is the one place that picks
the implementation (today :class:`govassist.core.chroma_index.ChromaIndex`).

Chunk metadata contract: ``{source, doc_type (adr|runbook|policy), title, section}``, plus
``path`` (see :class:`ChunkMetadata`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, TypedDict

if TYPE_CHECKING:
    from langchain_core.vectorstores import VectorStore

INDEX_NOT_BUILT = "Knowledge-base index not found. Build it with: python -m govassist.ingest"


class IndexNotBuiltError(RuntimeError):
    """Raised by a search when the knowledge-base index does not exist yet."""


class ChunkMetadata(TypedDict):
    """Metadata of one indexed chunk (written by :mod:`govassist.ingest`)."""

    source: str  # KB file name
    doc_type: str  # adr | runbook | policy
    title: str
    section: str
    path: str  # file path relative to the KB root: the source id of the incremental update


class RetrievedChunk(TypedDict):
    """One search hit: the chunk text, its metadata and its cosine distance to the query."""

    text: str
    metadata: ChunkMetadata
    distance: float  # 0 = identical; lower is more similar


class VectorIndex(Protocol):
    """The knowledge-base index in some vector store.

    Every implementation stores unit-length embeddings and reports hits as a **cosine
    distance** (0-2, lower is closer): the RAG grading gate (``grade_max_distance``) relies
    on that scale, so an adapter whose store reports a similarity converts it.
    """

    def built_version(self) -> str | None:
        """The ``index_version`` the index was built with, or ``None`` when it does not exist."""
        ...

    def recreate(self, version: str) -> None:
        """Drop the index if it exists and create it empty, stamped with ``version``."""
        ...

    def langchain_store(self) -> VectorStore:
        """The index as a LangChain vector store (what ``langchain_core.indexing.index`` writes to)."""
        ...

    def count(self) -> int:
        """Number of chunks in the index."""
        ...

    def search(self, query: str, k: int, where: dict[str, str] | None = None) -> list[RetrievedChunk]:
        """Top-``k`` chunks for ``query``, closest first; ``where`` filters on metadata equality.

        Raises :class:`IndexNotBuiltError` when the index does not exist.
        """
        ...
