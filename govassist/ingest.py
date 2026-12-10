"""Knowledge-base ingestion CLI and retrieval helper.

    python -m govassist.ingest

Pipeline: glob ``data/kb/**/*.md`` -> read (bad files are skipped with a WARNING) ->
clean -> heading-aware chunking (<= 800 chars, ~80 overlap) -> embed with
``all-MiniLM-L6-v2`` -> rebuild Chroma collection ``kb`` (drop + recreate, so a
re-run never duplicates chunks) -> print a document / chunk summary.

Chunk metadata (shared contract, read by the RAG subgraph, UI and eval):
``{source, doc_type (adr|runbook|policy), title, section}``.
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path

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
def _read_file(path: Path) -> str:
    return path.read_text(encoding="utf-8")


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
    except (OSError, UnicodeDecodeError) as exc:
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
_EMBEDDER = None
_CLIENTS: dict[str, object] = {}


def get_embedder():
    """Cached sentence-transformer (loaded once per process)."""
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer

        _EMBEDDER = SentenceTransformer(config.EMBEDDING_MODEL)
    return _EMBEDDER


def embed(texts: list[str]) -> list[list[float]]:
    vectors = get_embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return [list(map(float, v)) for v in vectors]


def get_client(chroma_dir: Path | str | None = None):
    """Cached Chroma ``PersistentClient`` per folder."""
    import chromadb

    path = str(chroma_dir or config.chroma_dir())
    if path not in _CLIENTS:
        _CLIENTS[path] = chromadb.PersistentClient(path=path)
    return _CLIENTS[path]


def reset_caches() -> None:
    """Forget cached Chroma clients (tests that switch index folders call this)."""
    _CLIENTS.clear()


def ingest(kb_dir: Path | str | None = None, chroma_dir: Path | str | None = None) -> dict:
    """Rebuild the index. Returns ``{documents, skipped, chunks, per_type}``."""
    kb_root = Path(kb_dir or config.kb_dir())
    files = sorted(p for p in kb_root.glob("**/*.md") if p.is_file())

    all_chunks: list[Chunk] = []
    ids: list[str] = []
    documents = skipped = 0
    per_type: dict[str, int] = {}
    for path in files:
        chunks = load_document(path, kb_root)
        if chunks is None:
            skipped += 1
            continue
        documents += 1
        per_type[chunks[0].doc_type] = per_type.get(chunks[0].doc_type, 0) + 1
        rel = path.relative_to(kb_root).as_posix()
        for n, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            ids.append(f"{rel}::{n}")

    client = get_client(chroma_dir)
    try:
        client.delete_collection(config.COLLECTION_NAME)
    except Exception:  # noqa: BLE001 - collection did not exist yet
        pass
    collection = client.create_collection(config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    if all_chunks:
        texts = [c.text for c in all_chunks]
        batch = 64
        for i in range(0, len(texts), batch):
            collection.add(
                ids=ids[i:i + batch],
                documents=texts[i:i + batch],
                embeddings=embed(texts[i:i + batch]),
                metadatas=[c.metadata for c in all_chunks[i:i + batch]],
            )
    return {"documents": documents, "skipped": skipped, "chunks": len(all_chunks), "per_type": per_type}


def search(query: str, k: int = config.TOP_K, chroma_dir: Path | str | None = None) -> list[dict]:
    """Top-``k`` chunks for ``query``: ``[{text, metadata, distance}]``, best first.

    ``distance`` is the cosine distance (0 = identical); lower is more similar.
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
    res = collection.query(query_embeddings=embed([query]), n_results=min(k, count))
    return [
        {"text": text, "metadata": dict(meta), "distance": float(dist)}
        for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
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
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    summary = ingest(args.kb_dir, args.chroma_dir)
    types = ", ".join(f"{t}={n}" for t, n in sorted(summary["per_type"].items())) or "none"
    print(
        f"Ingested {summary['documents']} documents ({types}); "
        f"skipped {summary['skipped']}; {summary['chunks']} chunks indexed "
        f"into collection '{config.COLLECTION_NAME}' at {args.chroma_dir or config.chroma_dir()}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
