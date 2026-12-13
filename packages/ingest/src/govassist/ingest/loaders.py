"""File formats: one loader per file suffix turns a file's bytes into Markdown-like text.

Every later step works on that text (front matter and headings included), so a new format
is one function here plus its suffix in ``LOADERS`` and in ``config.KB_FILE_SUFFIXES``
(the API recognises a cited file by those suffixes).
"""

from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import PurePosixPath

Loader = Callable[[bytes], str]


def _read_text(data: bytes) -> str:
    """A Markdown or plain-text file, as is (UTF-8)."""
    return data.decode("utf-8")


def _read_pdf(data: bytes) -> str:
    """A PDF as Markdown: the metadata title as ``#`` heading, one ``##`` section per page."""
    from pypdf import PdfReader  # imported lazily: only needed when the KB holds PDFs

    reader = PdfReader(io.BytesIO(data))
    title = str((reader.metadata.get("/Title") if reader.metadata else None) or "").strip()
    parts = [f"# {title}"] if title else []
    for number, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if text:
            parts.append(f"## Page {number}\n\n{text}")
    return "\n\n".join(parts)


LOADERS: dict[str, Loader] = {
    ".md": _read_text,
    ".markdown": _read_text,
    ".txt": _read_text,
    ".pdf": _read_pdf,
}


def loader_for(path: str) -> Loader | None:
    """The loader of the file at ``path`` by its suffix, or ``None`` for an unsupported format."""
    return LOADERS.get(PurePosixPath(path).suffix.lower())
