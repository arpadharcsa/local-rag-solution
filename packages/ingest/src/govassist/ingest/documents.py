"""Knowledge-base files -> chunks: find, read, clean and chunk one document.

A loader per file suffix (``LOADERS``) turns a file into Markdown-like text. A file that
cannot be read, or has nothing left after cleaning, is skipped with a WARNING, so one bad
file never stops the ingestion.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from pathlib import Path

from govassist.core import config

from .chunking import Chunk, build_chunks
from .markdown import clean_markdown, first_h1, parse_front_matter

logger = logging.getLogger(__name__)


def _read_text(path: Path) -> str:
    """A Markdown or plain-text file, as is."""
    return path.read_text(encoding="utf-8")


def _read_pdf(path: Path) -> str:
    """A PDF as Markdown: the metadata title as ``#`` heading, one ``##`` section per page."""
    from pypdf import PdfReader  # imported lazily: only needed when the KB holds PDFs

    reader = PdfReader(str(path))
    title = str((reader.metadata.get("/Title") if reader.metadata else None) or "").strip()
    parts = [f"# {title}"] if title else []
    for number, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if text:
            parts.append(f"## Page {number}\n\n{text}")
    return "\n\n".join(parts)


LOADERS: dict[str, Callable[[Path], str]] = {
    ".md": _read_text,
    ".markdown": _read_text,
    ".txt": _read_text,
    ".pdf": _read_pdf,
}


def kb_files(kb_root: Path) -> list[Path]:
    """Every file under ``kb_root`` that has a loader, in a stable order."""
    return sorted(path for path in kb_root.rglob("*") if path.is_file() and path.suffix.lower() in LOADERS)


def relative_path(path: Path, kb_root: Path) -> str:
    """The file's path under the KB folder: its key in the index (chunk metadata ``path``)."""
    return path.relative_to(kb_root).as_posix()


def file_hash(path: Path) -> str:
    """The sha256 of the file's bytes: a changed hash means the file must be re-embedded."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_document(path: Path, rel_path: str) -> list[Chunk] | None:
    """Chunks of one file, or ``None`` when it is unreadable or empty (WARNING logged).

    ``rel_path`` is the file's :func:`relative_path`; its top folder gives the doc type.
    """
    try:
        raw = LOADERS[path.suffix.lower()](path)
    except Exception as exc:  # noqa: BLE001 - OSError, UnicodeDecodeError, a corrupt PDF ...
        logger.warning("Skipping unreadable file %s: %s", path, exc)
        return None
    front_matter, body = parse_front_matter(raw)
    cleaned = clean_markdown(body)
    if not cleaned:
        logger.warning("Skipping empty file %s", path)
        return None
    chunks = build_chunks(
        cleaned,
        source=path.name,
        doc_type=_doc_type(rel_path, front_matter),
        title=front_matter.get("title") or first_h1(cleaned) or path.stem.replace("-", " "),
    )
    if not chunks:
        logger.warning("Skipping file %s: no content left after cleaning", path)
        return None
    return chunks


def _doc_type(rel_path: str, front_matter: dict[str, str]) -> str:
    """The front-matter ``doc_type``, else the one its top KB folder maps to (``adr/``, ``runbooks/`` ...)."""
    if front_matter.get("doc_type"):
        return front_matter["doc_type"].lower()
    top_folder = rel_path.split("/")[0].lower()
    return config.DOC_TYPE_BY_FOLDER.get(top_folder, config.DEFAULT_DOC_TYPE)
