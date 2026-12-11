"""USR-001-01: heading-aware, bounded, overlapping chunks (govassist.ingest.chunking)."""

from govassist.core import config
from govassist.ingest import chunking


def test_chunks_are_heading_aware_bounded_and_never_empty():
    long_para = " ".join(["word"] * 600)  # ~3000 chars
    text = f"# Doc\n\nIntro.\n\n## Section A\n\n{long_para}\n\n## Empty\n\n## Section B\n\nShort body."
    chunks = chunking.build_chunks(text, source="d.md", doc_type="adr", title="Doc")
    assert chunks
    assert all(c.text.strip() for c in chunks)
    assert all(len(c.text) <= config.CHUNK_MAX_CHARS for c in chunks)
    sections = [c.section for c in chunks]
    assert "Empty" not in sections  # heading without body is dropped
    assert sections.count("Section A") >= 4  # long paragraph was split
    assert {"Doc", "Section A", "Section B"} <= set(sections)
    for c in chunks:
        assert set(c.metadata) == {"source", "doc_type", "title", "section"}


def test_consecutive_chunks_of_a_section_overlap():
    para = " ".join(f"w{i}" for i in range(400))
    chunks = chunking.chunk_text(para, 600, 80)
    assert len(chunks) >= 3
    for a, b in zip(chunks, chunks[1:], strict=False):
        tail = a[-40:]
        assert tail.split()[-1] in b.split()[:20]
