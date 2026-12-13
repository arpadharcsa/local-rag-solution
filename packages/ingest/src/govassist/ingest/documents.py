"""One loaded document -> its cleaned body and the metadata every chunk of it carries.

Metadata: ``{source, doc_type, title, path}`` (the chunker adds ``section``). ``path`` is the
file's path under the KB root; the front-matter ``doc_type`` wins, else the path's top folder
decides it. The title is the front-matter ``title``, else the first ``#`` heading, else the
file name.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from govassist.core import config

from .markdown import clean_markdown, parse_front_matter

_H1 = re.compile(r"^# +(.+)$", re.M)


def prepare_document(path: str, text: str) -> tuple[dict[str, str], str]:
    """The chunk metadata and the cleaned body of the document at ``path`` (relative to the KB root)."""
    front_matter, body = parse_front_matter(text)
    body = clean_markdown(body)
    file = PurePosixPath(path)
    metadata = {
        "source": file.name,
        "doc_type": _doc_type(path, front_matter),
        "title": front_matter.get("title") or _first_h1(body) or file.stem.replace("-", " "),
        "path": path,
    }
    return metadata, body


def _first_h1(body: str) -> str | None:
    match = _H1.search(body)
    return match.group(1).strip() if match else None


def _doc_type(path: str, front_matter: dict[str, str]) -> str:
    """The front-matter ``doc_type``, else the one its top KB folder maps to (``adr/``, ``runbooks/`` ...)."""
    if front_matter.get("doc_type"):
        return front_matter["doc_type"].lower()
    top_folder = path.split("/")[0].lower()
    return config.DOC_TYPE_BY_FOLDER.get(top_folder, config.DEFAULT_DOC_TYPE)
