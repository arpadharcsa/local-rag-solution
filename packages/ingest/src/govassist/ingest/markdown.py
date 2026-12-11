"""Markdown text handling: front-matter, noise removal and headings.

Every loader turns its file into Markdown-like text, so this is the one place that knows
Markdown syntax. Headings survive cleaning because chunking splits on them.
"""

from __future__ import annotations

import re

_FRONT_MATTER = re.compile(r"\A﻿?---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.S)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_EMPHASIS = re.compile(r"(\*\*|__|`)")
_INLINE_SPACE = re.compile(r"[ \t ]+")
_BLANK_LINES = re.compile(r"\n{3,}")
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    """Split simple ``key: value`` YAML front-matter from the body (keys lower-cased)."""
    match = _FRONT_MATTER.match(raw)
    if not match:
        return {}, raw
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        key, colon, value = line.partition(":")
        if colon:
            meta[key.strip().lower()] = value.strip().strip("'\"")
    return meta, raw[match.end() :]


def clean_markdown(text: str) -> str:
    """Strip comments and markup noise and normalise whitespace; headings are kept."""
    text = _HTML_COMMENT.sub("", text)
    text = _IMAGE.sub(r"\1", text)  # keep the alt text
    text = _LINK.sub(r"\1", text)  # keep the link text
    text = _HTML_TAG.sub("", text)
    text = _EMPHASIS.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_INLINE_SPACE.sub(" ", line).strip() for line in text.split("\n")]
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def split_sections(text: str, default_section: str) -> list[tuple[str, str]]:
    """``[(section heading, body)]`` in document order; sections without a body are dropped.

    Text before the first heading belongs to ``default_section``.
    """
    sections: list[tuple[str, list[str]]] = [(default_section, [])]
    for line in text.split("\n"):
        heading = _HEADING.match(line)
        if heading:
            sections.append((heading.group(2).strip() or default_section, []))
        else:
            sections[-1][1].append(line)
    joined = [(name, "\n".join(lines).strip()) for name, lines in sections]
    return [(name, body) for name, body in joined if body]


def first_h1(text: str) -> str | None:
    """The text of the first ``# heading`` line, if any."""
    for line in text.split("\n"):
        heading = _HEADING.match(line)
        if heading and heading.group(1) == "#":
            return heading.group(2)
    return None
