"""Knowledge-base ingestion: the write side of the index.

    python -m govassist.ingest            # incremental: only new, changed and removed files
    python -m govassist.ingest --full     # drop and rebuild the whole index

Pipeline, one module per step:

1. :mod:`.documents`: find every file under ``data/kb/`` with a loader (Markdown, plain
   text, PDF) and read it; a bad file is skipped with a WARNING.
2. :mod:`.markdown`: strip front-matter and markup noise, keep the headings.
3. :mod:`.chunking`: heading-aware chunks (<= 800 chars, ~80 overlap; a PDF page is a section).
4. :mod:`.index`: embed with ``all-MiniLM-L6-v2`` and write to the Chroma collection.
5. :mod:`.pipeline`: does the above only for new and changed files and deletes removed
   ones; a change to the embedding model or the chunking settings rebuilds everything.
6. :mod:`.cli`: the command line and its one-line summary.

Chunk metadata (shared contract, read by the RAG subgraph, UI and eval):
``{source, doc_type (adr|runbook|policy), title, section}``, plus ``path`` and
``file_hash`` for the incremental update. Querying the index lives in
:mod:`govassist.core.store`.
"""

from .cli import main
from .pipeline import ingest

__all__ = ["ingest", "main"]
