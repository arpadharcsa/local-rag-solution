"""Markdown text handling: front-matter and noise removal.

Every loader turns its file into Markdown-like text, so this is the one place that cleans
Markdown syntax. Headings survive cleaning because chunking splits on them
(:mod:`govassist.ingest.documents`).
"""

from __future__ import annotations

import re

import yaml

_FRONT_MATTER = re.compile(r"\A﻿?---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.S)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_EMPHASIS = re.compile(r"(\*\*|__|`)")
_INLINE_SPACE = re.compile(r"[ \t ]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    """Split YAML front-matter from the body (keys lower-cased, values as strings).

    Front-matter that is not a YAML mapping is ignored (``{}``), the body is still returned.
    """
    match = _FRONT_MATTER.match(raw)
    if not match:
        return {}, raw
    try:
        data = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        data = None
    if not isinstance(data, dict):
        return {}, raw[match.end() :]
    meta = {str(key).lower(): str(value) for key, value in data.items() if value is not None}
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
