"""Knowledge-base files -> chunks: find, read, clean and chunk one document.

A loader per file suffix (``LOADERS``) turns a file into Markdown-like text. A file that
cannot be read, or has nothing left after cleaning, is skipped with a WARNING, so one bad
file never stops the ingestion.

Chunking is LangChain's: ``MarkdownHeaderTextSplitter`` cuts the document into sections at
its headings (a PDF page is a ``##`` section), then ``RecursiveCharacterTextSplitter`` cuts
each section into overlapping chunks, so a chunk never spans two sections. Every chunk
starts with ``<title> - <section>``: that tells the embedding model (and the reader of a
search hit) where the text comes from, and it counts towards ``CHUNK_MAX_CHARS``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from govassist.core import config

from .markdown import clean_markdown, parse_front_matter

logger = logging.getLogger(__name__)

_HEADING_LEVELS = [("#" * level, f"h{level}") for level in range(1, 7)]
_SECTION_SPLITTER = MarkdownHeaderTextSplitter(headers_to_split_on=_HEADING_LEVELS)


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


def load_document(path: Path, kb_root: Path) -> list[Document] | None:
    """Chunks of one file, or ``None`` when it is unreadable or empty (WARNING logged).

    Each chunk's metadata is ``{source, doc_type, title, section, path}``; ``path`` is the
    file's path under ``kb_root``, and its top folder gives the doc type.
    """
    try:
        raw = LOADERS[path.suffix.lower()](path)
    except Exception as exc:  # noqa: BLE001 - OSError, UnicodeDecodeError, a corrupt PDF ...
        logger.warning("Skipping unreadable file %s: %s", path, exc)
        return None
    front_matter, body = parse_front_matter(raw)
    sections = _SECTION_SPLITTER.split_text(clean_markdown(body))
    rel_path = path.relative_to(kb_root).as_posix()
    metadata = {
        "source": path.name,
        "doc_type": _doc_type(rel_path, front_matter),
        "title": front_matter.get("title") or _first_h1(sections) or path.stem.replace("-", " "),
        "path": rel_path,
    }
    chunks = [chunk for section in sections for chunk in _chunk_section(section, metadata)]
    if not chunks:
        logger.warning("Skipping empty file %s", path)
        return None
    return chunks


def _chunk_section(section: Document, metadata: dict[str, str]) -> list[Document]:
    """The overlapping chunks of one section, each prefixed with ``<title> - <section>``."""
    title = metadata["title"]
    name = _deepest_heading(section) or title
    prefix = f"{title}\n" if name == title else f"{title} - {name}\n"
    size = config.CHUNK_MAX_CHARS - len(prefix)
    # A long title leaves little room: the overlap must stay below the chunk size.
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=min(config.CHUNK_OVERLAP_CHARS, size // 2))
    return [
        Document(page_content=prefix + piece, metadata={**metadata, "section": name})
        for piece in splitter.split_text(section.page_content)
    ]


def _deepest_heading(section: Document) -> str | None:
    """The innermost heading the section sits under, if any."""
    for _, key in reversed(_HEADING_LEVELS):
        if section.metadata.get(key):
            return str(section.metadata[key])
    return None


def _first_h1(sections: list[Document]) -> str | None:
    return next((str(section.metadata["h1"]) for section in sections if section.metadata.get("h1")), None)


def _doc_type(rel_path: str, front_matter: dict[str, str]) -> str:
    """The front-matter ``doc_type``, else the one its top KB folder maps to (``adr/``, ``runbooks/`` ...)."""
    if front_matter.get("doc_type"):
        return front_matter["doc_type"].lower()
    top_folder = rel_path.split("/")[0].lower()
    return config.DOC_TYPE_BY_FOLDER.get(top_folder, config.DEFAULT_DOC_TYPE)
