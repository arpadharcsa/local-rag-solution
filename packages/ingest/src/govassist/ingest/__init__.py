"""Knowledge-base ingestion: the write side of the index.

    python -m govassist.ingest            # incremental: only new, changed and removed files
    python -m govassist.ingest --full     # drop and rebuild the whole index

Pipeline, one module per step:

1. :mod:`.markdown`: strip front-matter and markup noise, keep the headings.
2. :mod:`.documents`: find every file under ``data/kb/`` with a loader (Markdown, plain
   text, PDF), read it (a bad file is skipped with a WARNING) and cut it into heading-aware
   chunks (<= 800 chars, ~80 overlap; a PDF page is a section) with LangChain's splitters.
3. :mod:`.pipeline`: embed with ``all-MiniLM-L6-v2`` into the Chroma collection through
   LangChain's indexing API: only new chunks are embedded, stale ones are deleted; a change
   to the embedding model or the chunking settings rebuilds everything.
4. :mod:`.cli`: the command line and its one-line summary.

Chunk metadata (shared contract, read by the RAG subgraph, UI and eval):
``{source, doc_type (adr|runbook|policy), title, section}``, plus ``path`` (the file under
the KB folder) for the incremental update. Querying the index lives in
:mod:`govassist.core.store`.
"""

from .cli import main
from .pipeline import ingest

__all__ = ["ingest", "main"]
