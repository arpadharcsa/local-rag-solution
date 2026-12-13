"""The chunking strategies (govassist.ingest.chunking)."""

from govassist.core import config
from govassist.ingest.chunking import MarkdownSectionChunker

METADATA = {"source": "a.md", "doc_type": "policy", "title": "Alpha Policy", "path": "policies/a.md"}


def test_each_chunk_starts_with_title_and_section_and_carries_the_section():
    chunks = MarkdownSectionChunker().split("# Alpha Policy\n\n## Storage rules\n\nData stays in the EU.", METADATA)

    assert [chunk.page_content for chunk in chunks] == ["Alpha Policy - Storage rules\nData stays in the EU."]
    assert chunks[0].metadata == {**METADATA, "section": "Storage rules"}


def test_text_without_headings_is_one_section_named_after_the_title():
    chunks = MarkdownSectionChunker().split("Plain text only.", METADATA)

    assert chunks[0].page_content == "Alpha Policy\nPlain text only."
    assert chunks[0].metadata["section"] == "Alpha Policy"


def test_long_sections_are_cut_into_chunks_within_the_size_limit():
    text = "## Rules\n\n" + " ".join(f"Rule {number} applies to every workload." for number in range(200))

    chunks = MarkdownSectionChunker(max_chars=200, overlap=20).split(text, METADATA)

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 200 for chunk in chunks)


def test_empty_text_has_no_chunks():
    assert MarkdownSectionChunker().split("", METADATA) == []


def test_name_identifies_the_strategy_and_its_settings():
    assert MarkdownSectionChunker(max_chars=500, overlap=50).name == "markdown-sections:500/50"


def test_default_settings_are_read_when_the_chunker_is_created(monkeypatch):
    monkeypatch.setattr(config, "CHUNK_MAX_CHARS", 300)

    assert MarkdownSectionChunker().max_chars == 300
