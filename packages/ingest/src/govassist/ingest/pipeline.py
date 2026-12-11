"""Incremental ingestion: bring the index up to date with the knowledge-base folder.

Each file is compared with what the index holds for its path: an unchanged hash costs
nothing, a new or changed file is (re-)chunked and embedded, and the chunks of a file that
is gone, or became unreadable or empty, are deleted.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from govassist.core import config
from govassist.core.store import get_client

from . import index
from .documents import file_hash, kb_files, load_document, relative_path

if TYPE_CHECKING:
    from chromadb.api.models.Collection import Collection

logger = logging.getLogger(__name__)


class FileStatus(StrEnum):
    """What one ingestion run did with one KB file."""

    ADDED = "added"
    UPDATED = "updated"
    UNCHANGED = "unchanged"
    SKIPPED = "skipped"  # unreadable or empty: not in the index after the run


@dataclass(frozen=True)
class FileOutcome:
    """The status of one file, and its doc type when it is in the index after the run."""

    status: FileStatus
    doc_type: str | None = None


_SKIPPED = FileOutcome(FileStatus.SKIPPED)


@dataclass
class IngestSummary:
    """What one :func:`ingest` run did. Every count is of files, except ``chunks``."""

    documents: int = 0  # files in the index after the run
    skipped: int = 0  # unreadable or empty files
    chunks: int = 0  # chunks in the index after the run
    per_type: dict[str, int] = field(default_factory=dict)  # doc_type -> indexed files
    added: int = 0
    updated: int = 0
    removed: int = 0
    unchanged: int = 0
    rebuilt: bool = False  # the index was built from scratch

    def record(self, outcome: FileOutcome) -> None:
        """Count one file's outcome."""
        match outcome.status:
            case FileStatus.ADDED:
                self.added += 1
            case FileStatus.UPDATED:
                self.updated += 1
            case FileStatus.UNCHANGED:
                self.unchanged += 1
            case FileStatus.SKIPPED:
                self.skipped += 1
        if outcome.doc_type is not None:
            self.documents += 1
            self.per_type[outcome.doc_type] = self.per_type.get(outcome.doc_type, 0) + 1


def ingest(kb_dir: Path | str | None = None, chroma_dir: Path | str | None = None, full: bool = False) -> IngestSummary:
    """Bring the index up to date with the knowledge base (``full``: rebuild it)."""
    kb_root = Path(kb_dir or config.kb_dir())
    collection, rebuilt = index.open_collection(get_client(chroma_dir), rebuild=full)
    previously_indexed = {} if rebuilt else index.indexed_files(collection)
    summary = IngestSummary(rebuilt=rebuilt)

    still_indexed: set[str] = set()
    for path in kb_files(kb_root):
        rel_path = relative_path(path, kb_root)
        outcome = _sync_file(collection, path, rel_path, previously_indexed.get(rel_path))
        summary.record(outcome)
        if outcome.status is not FileStatus.SKIPPED:
            still_indexed.add(rel_path)

    for rel_path in previously_indexed.keys() - still_indexed:  # deleted, or now unreadable or empty
        index.delete_file(collection, rel_path)
        summary.removed += 1

    summary.chunks = collection.count()
    return summary


def _sync_file(collection: Collection, path: Path, rel_path: str, indexed: index.IndexedFile | None) -> FileOutcome:
    """Bring one file's chunks up to date with the file; ``indexed`` is what the index holds for it."""
    try:
        digest = file_hash(path)
    except OSError as exc:
        logger.warning("Skipping unreadable file %s: %s", path, exc)
        return _SKIPPED
    if indexed is not None and indexed.file_hash == digest:
        return FileOutcome(FileStatus.UNCHANGED, indexed.doc_type)

    chunks = load_document(path, rel_path)
    if chunks is None:
        return _SKIPPED
    if indexed is not None:
        index.delete_file(collection, rel_path)
    index.add_chunks(collection, rel_path, digest, chunks)
    status = FileStatus.ADDED if indexed is None else FileStatus.UPDATED
    return FileOutcome(status, chunks[0].doc_type)
