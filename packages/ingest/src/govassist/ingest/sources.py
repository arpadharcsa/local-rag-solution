"""Where the knowledge-base files come from: the :class:`DocumentSource` port and its adapters.

A source only lists and reads files; what a file's bytes mean is the loaders' business
(:mod:`govassist.ingest.loaders`), so a new storage (an object store, a wiki export ...)
needs a new source, not new loaders.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class DocumentSource(Protocol):
    """A storage holding the knowledge-base files."""

    def paths(self) -> Iterator[str]:
        """Every file, as a POSIX path relative to the source root, in a stable order.

        The path is the document's id in the index (chunk metadata ``path``) and its top folder
        gives the doc type, so it must stay the same across runs for an unchanged file.
        """
        ...

    def read_bytes(self, path: str) -> bytes:
        """The content of the file at ``path`` (one of :meth:`paths`); raises ``OSError`` when unreadable."""
        ...


@dataclass(frozen=True)
class LocalFolderSource:
    """Every file under a local folder, subfolders included."""

    root: Path

    def paths(self) -> Iterator[str]:
        """Every file under ``root``, sorted."""
        files = sorted(path for path in self.root.rglob("*") if path.is_file())
        return (path.relative_to(self.root).as_posix() for path in files)

    def read_bytes(self, path: str) -> bytes:
        """The file's bytes."""
        return (self.root / path).read_bytes()
