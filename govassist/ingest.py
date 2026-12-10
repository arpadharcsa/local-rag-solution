"""Knowledge-base ingestion CLI and retrieval helper.

    python -m govassist.ingest            # incremental: only new, changed and removed files
    python -m govassist.ingest --full     # drop and rebuild the whole index

Pipeline: find every file under ``data/kb/`` with a registered loader (``LOADERS``:
Markdown, plain text, PDF) -> read (bad files are skipped with a WARNING) -> clean ->
heading-aware chunking (<= 800 chars, ~80 overlap; a PDF page is a section) -> embed with
``all-MiniLM-L6-v2`` -> Chroma collection -> print a document / chunk summary.

Incremental by default: every chunk records its file's ``path`` and content hash
(``file_hash``); a re-run re-embeds only files whose hash changed, adds new ones and
deletes the chunks of removed ones. A change to the embedding model or the chunking
settings (``INDEX_VERSION``) rebuilds everything. Re-runs never duplicate chunks.

Chunk metadata (shared contract, read by the RAG subgraph, UI and eval):
``{source, doc_type (adr|runbook|policy), title, section}``, plus ``path`` and
``file_hash`` for the incremental update.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import config

logger = logging.getLogger(__name__)


class IndexNotBuiltError(RuntimeError):
    """Raised by :func:`search` when the Chroma collection does not exist yet."""


# ------------------------------------------------------------------------ cleaning
_FRONT_MATTER = re.compile(r"\A\ufeff?---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.S)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_EMPHASIS = re.compile(r"(\*\*|__|`)")
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    """Split simple ``key: value`` YAML front-matter from the body."""
    match = _FRONT_MATTER.match(raw)
    if not match:
        return {}, raw
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, _, value = line.partition(":")
            meta[key.strip().lower()] = value.strip().strip("'\"")
    return meta, raw[match.end():]


def clean_markdown(text: str) -> str:
    """Strip comments / markup noise and normalise whitespace (headings are kept)."""
    text = _HTML_COMMENT.sub("", text)
    text = _IMAGE.sub(r"\1", text)
    text = _LINK.sub(r"\1", text)
    text = _HTML_TAG.sub("", text)
    text = _EMPHASIS.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t\u00a0]+", " ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ------------------------------------------------------------------------ chunking
@dataclass
class Chunk:
    text: str
    source: str
    doc_type: str
    title: str
    section: str

    @property
    def metadata(self) -> dict[str, str]:
        return {"source": self.source, "doc_type": self.doc_type, "title": self.title, "section": self.section}


def split_sections(text: str, default_section: str) -> list[tuple[str, str]]:
    """Heading-aware split: ``[(section heading, body)]`` in document order."""
    sections: list[tuple[str, list[str]]] = [(default_section, [])]
    for line in text.split("\n"):
        m = _HEADING.match(line)
        if m:
            sections.append((m.group(2).strip() or default_section, []))
        else:
            sections[-1][1].append(line)
    return [(name, "\n".join(body).strip()) for name, body in sections if "\n".join(body).strip()]


def _word_cut(text: str, limit: int) -> tuple[str, str]:
    """Cut ``text`` at <= limit chars on a whitespace boundary when possible."""
    if len(text) <= limit:
        return text, ""
    cut = text.rfind(" ", 0, limit + 1)
    if cut < limit // 2:
        cut = limit
    return text[:cut].rstrip(), text[cut:].lstrip()


def _tail(text: str, overlap: int) -> str:
    """Last <= overlap chars of text, starting on a word boundary."""
    if overlap <= 0 or len(text) <= overlap:
        return "" if overlap <= 0 else text
    piece = text[-overlap:]
    space = piece.find(" ")
    return piece[space + 1:] if space != -1 else piece


def chunk_text(body: str, max_chars: int, overlap: int) -> list[str]:
    """Pack paragraphs greedily into chunks of <= ``max_chars``.

    Oversized paragraphs are cut on word boundaries. Consecutive chunks of the same
    section share ~``overlap`` characters. Empty chunks are never returned.
    """
    if overlap >= max_chars // 2:  # guarantees progress when splitting
        overlap = 0
    units: list[str] = []
    for para in re.split(r"\n\s*\n", body):
        para = para.strip()
        while para:
            piece, rest = _word_cut(para, max_chars)
            if piece:
                units.append(piece)
            # carry the tail of the cut piece into the next one (overlap)
            para = f"{_tail(piece, overlap)} {rest}".strip() if rest else ""

    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}" if current else unit
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
            lead = _tail(current, overlap)
            candidate = f"{lead} {unit}".strip()
            current = candidate if len(candidate) <= max_chars else unit
        else:
            current = unit
    if current:
        chunks.append(current)
    return [c for c in chunks if c.strip()]


def build_chunks(
    cleaned: str, *, source: str, doc_type: str, title: str,
    max_chars: int = config.CHUNK_MAX_CHARS, overlap: int = config.CHUNK_OVERLAP_CHARS,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section, body in split_sections(cleaned, default_section=title):
        prefix = f"{title} - {section}\n" if section != title else f"{title}\n"
        budget = max_chars - len(prefix)
        for piece in chunk_text(body, budget, overlap):
            chunks.append(Chunk(prefix + piece, source, doc_type, title, section))
    return chunks


# ----------------------------------------------------------------------- documents
def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _read_pdf(path: Path) -> str:
    """A PDF as Markdown: the metadata title as ``#`` heading, one ``##`` section per page."""
    from pypdf import PdfReader  # imported lazily: only needed when the KB holds PDFs

    reader = PdfReader(str(path))
    title = str((reader.metadata.get("/Title") if reader.metadata else None) or "").strip()
    parts = [f"# {title}"] if title else []
    for n, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if text:
            parts.append(f"## Page {n}\n\n{text}")
    return "\n\n".join(parts)


# file suffix -> reader returning Markdown-like text (headings become sections)
LOADERS = {".md": _read_text, ".markdown": _read_text, ".txt": _read_text, ".pdf": _read_pdf}


def _read_file(path: Path) -> str:
    return LOADERS[path.suffix.lower()](path)


def kb_files(kb_root: Path) -> list[Path]:
    """Every file under ``kb_root`` that has a loader, in a stable order."""
    return sorted(p for p in kb_root.rglob("*") if p.is_file() and p.suffix.lower() in LOADERS)


def _doc_type_for(path: Path, kb_root: Path, front: dict[str, str]) -> str:
    if front.get("doc_type"):
        return front["doc_type"].lower()
    try:
        folder = path.relative_to(kb_root).parts[0].lower()
    except (ValueError, IndexError):
        folder = path.parent.name.lower()
    return config.DOC_TYPE_BY_FOLDER.get(folder, "policy")


def load_document(path: Path, kb_root: Path) -> list[Chunk] | None:
    """Chunks of one file, or ``None`` when it is unreadable or empty (WARNING logged)."""
    try:
        raw = _read_file(path)
    except Exception as exc:  # noqa: BLE001 - OSError, UnicodeDecodeError, a corrupt PDF ...
        logger.warning("Skipping unreadable file %s: %s", path, exc)
        return None
    front, body = parse_front_matter(raw)
    cleaned = clean_markdown(body)
    if not cleaned:
        logger.warning("Skipping empty file %s", path)
        return None
    first_h1 = next((m.group(2) for ln in cleaned.split("\n") if (m := _HEADING.match(ln)) and m.group(1) == "#"), None)
    title = front.get("title") or first_h1 or path.stem.replace("-", " ")
    chunks = build_chunks(
        cleaned, source=path.name, doc_type=_doc_type_for(path, kb_root, front), title=title
    )
    if not chunks:
        logger.warning("Skipping file %s: no content left after cleaning", path)
        return None
    return chunks


# ------------------------------------------------------------------ embedding/index
# Both are created lazily and shared by every thread (Streamlit sessions, load-test
# workers). Creating either one from two threads at once fails (Chroma raises
# KeyError / AttributeError / "Could not connect to tenant"), so creation is serialised
# behind one lock with a double check; the fast path after creation takes no lock.
_EMBEDDER = None
_CLIENTS: dict[str, object] = {}
_INIT_LOCK = threading.RLock()


def get_embedder():
    """Cached sentence-transformer (loaded once per process, thread-safe)."""
    global _EMBEDDER
    if _EMBEDDER is None:
        with _INIT_LOCK:
            if _EMBEDDER is None:
                from sentence_transformers import SentenceTransformer

                _EMBEDDER = SentenceTransformer(config.EMBEDDING_MODEL)
    return _EMBEDDER


def embed(texts: list[str]) -> list[list[float]]:
    vectors = get_embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return [list(map(float, v)) for v in vectors]


def get_client(chroma_dir: Path | str | None = None):
    """Cached Chroma ``PersistentClient`` per folder (thread-safe)."""
    path = str(chroma_dir or config.chroma_dir())
    client = _CLIENTS.get(path)
    if client is None:
        with _INIT_LOCK:
            client = _CLIENTS.get(path)
            if client is None:
                import chromadb

                client = _CLIENTS[path] = chromadb.PersistentClient(path=path)
    return client


def reset_caches() -> None:
    """Forget cached Chroma clients (tests that switch index folders call this)."""
    with _INIT_LOCK:
        _CLIENTS.clear()


def warm_up(chroma_dir: Path | str | None = None) -> float:
    """Load the embedding model and open the index before serving; returns the seconds taken.

    Moves the one-off cold start (model load, first encode, index open) out of the first
    queries. When the index is not built yet only the model is loaded (no error).
    """
    start = time.perf_counter()
    embed(["warm-up"])
    if index_exists(chroma_dir):
        search("warm-up", k=1, chroma_dir=chroma_dir)
    return time.perf_counter() - start


# Bump when the chunking or cleaning changes in a way that needs every file re-chunked.
PIPELINE_VERSION = 2


def index_version() -> str:
    """Identifies how chunks are produced; an index built differently is rebuilt."""
    return (f"pipeline={PIPELINE_VERSION};model={config.EMBEDDING_MODEL};"
            f"chunk={config.CHUNK_MAX_CHARS};overlap={config.CHUNK_OVERLAP_CHARS}")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _indexed_files(collection) -> dict[str, str]:
    """``path -> file_hash`` of every file in the collection."""
    metas = collection.get(include=["metadatas"])["metadatas"] or []
    return {m["path"]: m["file_hash"] for m in metas if m and "path" in m and "file_hash" in m}


def _add_chunks(collection, rel: str, digest: str, chunks: list[Chunk]) -> None:
    texts = [c.text for c in chunks]
    batch = 64
    for i in range(0, len(texts), batch):
        collection.add(
            ids=[f"{rel}::{n}" for n in range(i, min(i + batch, len(texts)))],
            documents=texts[i:i + batch],
            embeddings=embed(texts[i:i + batch]),
            metadatas=[{**c.metadata, "path": rel, "file_hash": digest} for c in chunks[i:i + batch]],
        )


def _open_collection(client: Any, full: bool) -> tuple[Any, bool]:
    """The collection to update and whether it was (re)built from scratch."""
    version = index_version()
    if not full:
        try:
            collection = client.get_collection(config.COLLECTION_NAME)
            if (collection.metadata or {}).get("index_version") == version:
                return collection, False
            built_as = (collection.metadata or {}).get("index_version")
            logger.info("Index was built differently (%s): rebuilding it", built_as)
        except Exception:  # noqa: BLE001 - no collection yet
            pass
    try:
        client.delete_collection(config.COLLECTION_NAME)
    except Exception:  # noqa: BLE001 - collection did not exist yet
        pass
    metadata = {"hnsw:space": "cosine", "index_version": version}
    return client.create_collection(config.COLLECTION_NAME, metadata=metadata), True


def ingest(kb_dir: Path | str | None = None, chroma_dir: Path | str | None = None, full: bool = False) -> dict:
    """Bring the index up to date with the knowledge base (``full``: rebuild it).

    Returns ``{documents, skipped, chunks, per_type, added, updated, removed, unchanged,
    rebuilt}``: ``documents``/``per_type`` count every indexed file, ``chunks`` the
    collection size; ``added``/``updated``/``removed``/``unchanged`` count files.
    """
    kb_root = Path(kb_dir or config.kb_dir())
    collection, rebuilt = _open_collection(get_client(chroma_dir), full)
    indexed = {} if rebuilt else _indexed_files(collection)

    documents = skipped = 0
    per_type: dict[str, int] = {}
    counts = {"added": 0, "updated": 0, "removed": 0, "unchanged": 0}
    seen: set[str] = set()
    for path in kb_files(kb_root):
        rel = path.relative_to(kb_root).as_posix()
        try:
            digest = file_hash(path)
        except OSError as exc:
            logger.warning("Skipping unreadable file %s: %s", path, exc)
            skipped += 1
            continue
        if indexed.get(rel) == digest:  # unchanged: keep its chunks, embed nothing
            seen.add(rel)
            documents += 1
            counts["unchanged"] += 1
            doc_type = collection.get(where={"path": rel}, limit=1, include=["metadatas"])["metadatas"][0]["doc_type"]
            per_type[doc_type] = per_type.get(doc_type, 0) + 1
            continue
        chunks = load_document(path, kb_root)
        if chunks is None:  # unreadable or empty now: handled like a removed file below
            skipped += 1
            continue
        seen.add(rel)
        if rel in indexed:
            collection.delete(where={"path": rel})
            counts["updated"] += 1
        else:
            counts["added"] += 1
        _add_chunks(collection, rel, digest, chunks)
        documents += 1
        per_type[chunks[0].doc_type] = per_type.get(chunks[0].doc_type, 0) + 1
    for rel in set(indexed) - seen:
        collection.delete(where={"path": rel})
        counts["removed"] += 1
    return {"documents": documents, "skipped": skipped, "chunks": collection.count(), "per_type": per_type,
            **counts, "rebuilt": rebuilt}


def search(query: str, k: int = config.TOP_K, chroma_dir: Path | str | None = None,
           where: dict | None = None) -> list[dict]:
    """Top-``k`` chunks for ``query``: ``[{text, metadata, distance}]``, best first.

    ``distance`` is the cosine distance (0 = identical); lower is more similar.
    ``where`` is an optional Chroma metadata filter, e.g. ``{"source": "x.md"}``.
    """
    client = get_client(chroma_dir)
    try:
        collection = client.get_collection(config.COLLECTION_NAME)
    except Exception as exc:  # noqa: BLE001
        raise IndexNotBuiltError(
            "Knowledge-base index not found. Build it with: python -m govassist.ingest"
        ) from exc
    count = collection.count()
    if count == 0:
        return []
    res = collection.query(query_embeddings=embed([query]), n_results=min(k, count), where=where or None)
    return [
        {"text": text, "metadata": dict(meta), "distance": float(dist)}
        for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True)
    ]


def index_exists(chroma_dir: Path | str | None = None) -> bool:
    try:
        get_client(chroma_dir).get_collection(config.COLLECTION_NAME)
        return True
    except Exception:  # noqa: BLE001
        return False


# ------------------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the local knowledge-base vector index.")
    parser.add_argument("--kb-dir", default=None, help="knowledge-base folder (default: data/kb)")
    parser.add_argument("--chroma-dir", default=None, help="index folder (default: ./.chroma)")
    parser.add_argument("--full", action="store_true", help="drop and rebuild the whole index")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    summary = ingest(args.kb_dir, args.chroma_dir, full=args.full)
    types = ", ".join(f"{t}={n}" for t, n in sorted(summary["per_type"].items())) or "none"
    how = "rebuilt" if summary["rebuilt"] else "updated"
    print(
        f"Ingested {summary['documents']} documents ({types}); "
        f"skipped {summary['skipped']}; {summary['chunks']} chunks indexed "
        f"into collection '{config.COLLECTION_NAME}' at {args.chroma_dir or config.chroma_dir()} "
        f"({how}: {summary['added']} added, {summary['updated']} changed, {summary['removed']} removed, "
        f"{summary['unchanged']} unchanged)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
