"""Knowledge-base ingestion: the write side of the index.

    python -m govassist.ingest            # incremental: only new, changed and removed files
    python -m govassist.ingest --full     # drop and rebuild the whole index

The process (:mod:`.pipeline`) is a stream of stages, each behind a small seam:

1. discover + read: a ``DocumentSource`` (:mod:`.sources`); default ``LocalFolderSource``
   (the files under ``data/kb``).
2. load: the loader for the file's suffix (:mod:`.loaders`); Markdown, plain text, PDF, each
   turned into Markdown-like text.
3. prepare: front matter, cleaning and chunk metadata (:mod:`.documents`, :mod:`.markdown`).
4. chunk: a ``Chunker`` (:mod:`.chunking`); default ``MarkdownSectionChunker`` (heading-aware,
   <= 800 chars, ~80 overlap).
5. embed + write: a ``VectorIndex`` (:mod:`govassist.core.vector_index`); default
   ``ChromaIndex`` with ``all-MiniLM-L6-v2``.

:func:`.pipeline.ingest` wires the defaults together (the vector store comes from
:func:`govassist.core.store.open_vector_index`); :func:`.pipeline.run` is the process itself.
Re-runs are incremental (LangChain's indexing API); a change to the embedding model or the
chunker rebuilds the index. :mod:`.cli` is the command line and its summary (counts and
seconds per stage).

Chunk metadata (shared contract, read by the RAG subgraph, UI and eval):
``{source, doc_type (adr|runbook|policy), title, section}``, plus ``path`` (the file under
the KB root) for the incremental update. Querying the index lives in
:mod:`govassist.core.store`.
"""

from .cli import main
from .pipeline import ingest

__all__ = ["ingest", "main"]
