"""The ingestion process over in-memory fakes (govassist.ingest.pipeline.run).

The source, the vector index and the record manager are in-memory, the embeddings
deterministic fakes: no files, no embedding model, no Chroma.
"""

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.indexing import InMemoryRecordManager
from langchain_core.vectorstores import InMemoryVectorStore

from govassist.ingest import pipeline
from govassist.ingest.chunking import MarkdownSectionChunker


@dataclass
class DictSource:
    """A source over a ``path -> bytes`` dict."""

    files: dict[str, bytes]

    def paths(self) -> Iterator[str]:
        return iter(sorted(self.files))

    def read_bytes(self, path: str) -> bytes:
        return self.files[path]


def _empty_store() -> InMemoryVectorStore:
    return InMemoryVectorStore(DeterministicFakeEmbedding(size=8))


@dataclass
class InMemoryIndex:
    """A VectorIndex over LangChain's in-memory vector store."""

    version: str | None = None
    store: InMemoryVectorStore = field(default_factory=_empty_store)

    def built_version(self) -> str | None:
        return self.version

    def recreate(self, version: str) -> None:
        self.version, self.store = version, _empty_store()

    def langchain_store(self) -> InMemoryVectorStore:
        return self.store

    def count(self) -> int:
        return len(self.store.store)

    def search(self, query, k, where=None):
        hits = self.store.similarity_search_with_score(query, k=k)
        return [{"text": doc.page_content, "metadata": doc.metadata, "distance": 1 - score} for doc, score in hits]


@pytest.fixture
def source():
    return DictSource(
        {
            "policies/a.md": b"# Alpha Policy\n\nData stays in the EU.",
            "adr/b.md": b"# Beta Decision\n\nWe self-host models.",
        }
    )


@pytest.fixture
def index():
    return InMemoryIndex()


@pytest.fixture
def records():
    return InMemoryRecordManager("test")


def _run(source, index, records, chunker=None, full=False):
    return pipeline.run(source, chunker or MarkdownSectionChunker(), index, records, full=full)


def test_the_first_run_builds_the_index_from_every_file(source, index, records):
    summary = _run(source, index, records)

    assert summary.rebuilt and summary.documents == 2 and summary.skipped == 0
    assert summary.per_type == {"adr": 1, "policy": 1}
    assert summary.added == summary.chunks == index.count() == 2


def test_a_rerun_with_nothing_changed_adds_nothing(source, index, records):
    _run(source, index, records)

    summary = _run(source, index, records)

    assert (summary.rebuilt, summary.added, summary.unchanged, summary.removed) == (False, 0, 2, 0)


def test_changed_and_removed_files_are_replaced_and_deleted(source, index, records):
    _run(source, index, records)
    source.files["policies/a.md"] = b"# Alpha Policy\n\nRewritten: data stays in eu-central."
    del source.files["adr/b.md"]

    summary = _run(source, index, records)

    assert (summary.added, summary.unchanged, summary.removed) == (1, 0, 2)
    assert [entry["text"] for entry in index.store.store.values()] == [
        "Alpha Policy\nRewritten: data stays in eu-central."
    ]


def test_unreadable_and_empty_files_are_skipped_with_a_warning(source, index, records, caplog):
    source.files["policies/broken.md"] = b"\xff\xfe\x80"
    source.files["policies/empty.md"] = b""

    with caplog.at_level(logging.WARNING, logger="govassist.ingest"):
        summary = _run(source, index, records)

    assert summary.documents == 2 and summary.skipped == 2
    warned = " ".join(record.message for record in caplog.records)
    assert "policies/broken.md" in warned and "policies/empty.md" in warned


def test_a_file_without_a_loader_is_ignored(source, index, records):
    source.files["policies/c.docx"] = b"no loader for this"

    summary = _run(source, index, records)

    assert summary.documents == 2 and summary.skipped == 0


def test_a_different_chunker_rebuilds_the_index(source, index, records):
    _run(source, index, records, chunker=MarkdownSectionChunker(max_chars=800))

    summary = _run(source, index, records, chunker=MarkdownSectionChunker(max_chars=400))

    assert summary.rebuilt and summary.added == summary.chunks and summary.unchanged == 0
    assert "chunker=markdown-sections:400/" in index.version


def test_full_rebuilds_even_when_nothing_changed(source, index, records):
    _run(source, index, records)

    summary = _run(source, index, records, full=True)

    assert summary.rebuilt and summary.added == summary.chunks == 2


def test_every_stage_reports_its_seconds(source, index, records):
    summary = _run(source, index, records)

    assert set(summary.seconds) == set(pipeline.STAGES)
    assert all(seconds >= 0 for seconds in summary.seconds.values())
    assert summary.seconds["total"] >= summary.seconds["embed_write"]
