"""Heading-aware chunking: one cleaned document -> bounded, overlapping chunks.

Each section (see :func:`~govassist.ingest.markdown.split_sections`) is chunked on its own,
so a chunk never spans two sections. Within a section, paragraphs are packed greedily into
chunks of at most ``max_chars``; a paragraph that is longer than that is first cut on word
boundaries. Consecutive chunks of a section share about ``overlap`` characters, so a
sentence cut at a chunk boundary is still found whole in one of them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from govassist.core import config

from .markdown import split_sections

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


@dataclass
class Chunk:
    """One piece of a document, with the metadata the index stores next to it."""

    text: str
    source: str
    doc_type: str
    title: str
    section: str

    @property
    def metadata(self) -> dict[str, str]:
        """The chunk metadata contract: ``{source, doc_type, title, section}``."""
        return {"source": self.source, "doc_type": self.doc_type, "title": self.title, "section": self.section}


def build_chunks(
    cleaned: str,
    *,
    source: str,
    doc_type: str,
    title: str,
    max_chars: int = config.CHUNK_MAX_CHARS,
    overlap: int = config.CHUNK_OVERLAP_CHARS,
) -> list[Chunk]:
    """Section-aware chunks of one cleaned document; each starts with ``<title> - <section>``.

    The prefix tells the embedding model (and the reader of a search hit) where the text
    comes from; it counts towards ``max_chars``.
    """
    chunks: list[Chunk] = []
    for section, body in split_sections(cleaned, default_section=title):
        prefix = f"{title}\n" if section == title else f"{title} - {section}\n"
        for piece in chunk_text(body, max_chars - len(prefix), overlap):
            chunks.append(Chunk(prefix + piece, source, doc_type, title, section))
    return chunks


def chunk_text(body: str, max_chars: int, overlap: int) -> list[str]:
    """Pack the paragraphs of ``body`` into non-empty chunks of at most ``max_chars``."""
    if overlap >= max_chars // 2:  # a larger overlap could stop a long paragraph from shrinking
        overlap = 0
    pieces = [
        piece
        for paragraph in _PARAGRAPH_BREAK.split(body)
        for piece in _split_long_paragraph(paragraph, max_chars, overlap)
    ]
    return _pack(pieces, max_chars, overlap)


def _split_long_paragraph(paragraph: str, max_chars: int, overlap: int) -> list[str]:
    """The paragraph itself when it fits, otherwise overlapping pieces of at most ``max_chars``."""
    pieces: list[str] = []
    rest = paragraph.strip()
    while rest:
        piece, rest = _cut_at_word(rest, max_chars)
        if piece:
            pieces.append(piece)
        if rest:
            rest = f"{_overlap_tail(piece, overlap)} {rest}".strip()
    return pieces


def _pack(pieces: list[str], max_chars: int, overlap: int) -> list[str]:
    """Join pieces with blank lines while they fit; a new chunk starts with the last one's tail."""
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        joined = f"{current}\n\n{piece}" if current else piece
        if len(joined) <= max_chars:
            current = joined
            continue
        if current:
            chunks.append(current)
        with_overlap = f"{_overlap_tail(current, overlap)} {piece}".strip()
        current = with_overlap if len(with_overlap) <= max_chars else piece
    if current:
        chunks.append(current)
    return chunks


def _cut_at_word(text: str, limit: int) -> tuple[str, str]:
    """``(head, rest)`` with ``head`` at most ``limit`` chars, cut on a space when one is near.

    "Near" means in the second half of the limit; otherwise (one very long word) the text
    is cut hard at ``limit``.
    """
    if len(text) <= limit:
        return text, ""
    cut = text.rfind(" ", 0, limit + 1)
    if cut < limit // 2:
        cut = limit
    return text[:cut].rstrip(), text[cut:].lstrip()


def _overlap_tail(text: str, overlap: int) -> str:
    """The last ``overlap`` chars of ``text``, without the partial word they start with."""
    if overlap <= 0:
        return ""
    if len(text) <= overlap:
        return text
    tail = text[-overlap:]
    _, space, after_first_space = tail.partition(" ")
    return after_first_space if space else tail
