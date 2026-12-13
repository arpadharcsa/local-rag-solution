"""Chunking strategies: the :class:`Chunker` port and the default heading-aware chunker.

A chunker cuts one cleaned document into the chunks that are embedded. Its ``name`` is part
of the index version (:func:`govassist.ingest.pipeline.index_version`), so switching the
strategy or its settings rebuilds the index instead of mixing two kinds of chunks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from govassist.core import config

_HEADING_LEVELS = [("#" * level, f"h{level}") for level in range(1, 7)]
_SECTION_SPLITTER = MarkdownHeaderTextSplitter(headers_to_split_on=_HEADING_LEVELS)


class Chunker(Protocol):
    """Cuts one document into chunks."""

    @property
    def name(self) -> str:
        """Identifies the strategy and its settings (part of the index version)."""
        ...

    def split(self, text: str, metadata: dict[str, str]) -> list[Document]:
        """The chunks of ``text`` (cleaned Markdown); each carries ``metadata`` plus its ``section``."""
        ...


@dataclass(frozen=True)
class MarkdownSectionChunker:
    """Sections at the headings, then overlapping chunks of at most ``max_chars`` per section.

    LangChain's ``MarkdownHeaderTextSplitter`` cuts the document at its headings (a PDF page
    is a ``##`` section), then ``RecursiveCharacterTextSplitter`` cuts each section, so a
    chunk never spans two sections. Every chunk starts with ``<title> - <section>``: that
    tells the embedding model (and the reader of a search hit) where the text comes from,
    and it counts towards ``max_chars``.
    """

    # Read when the chunker is created, not at import, so a changed setting is picked up.
    max_chars: int = field(default_factory=lambda: config.CHUNK_MAX_CHARS)
    overlap: int = field(default_factory=lambda: config.CHUNK_OVERLAP_CHARS)

    @property
    def name(self) -> str:
        """``markdown-sections:<max_chars>/<overlap>``."""
        return f"markdown-sections:{self.max_chars}/{self.overlap}"

    def split(self, text: str, metadata: dict[str, str]) -> list[Document]:
        """The chunks of every section, in document order."""
        sections = _SECTION_SPLITTER.split_text(text)
        return [chunk for section in sections for chunk in self._chunk_section(section, metadata)]

    def _chunk_section(self, section: Document, metadata: dict[str, str]) -> list[Document]:
        """The overlapping chunks of one section, each prefixed with ``<title> - <section>``."""
        title = metadata["title"]
        name = _deepest_heading(section) or title
        prefix = f"{title}\n" if name == title else f"{title} - {name}\n"
        size = self.max_chars - len(prefix)
        # A long title leaves little room: the overlap must stay below the chunk size.
        splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=min(self.overlap, size // 2))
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
