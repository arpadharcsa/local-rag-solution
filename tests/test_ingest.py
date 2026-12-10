"""USR-001-01: ingestion, cleaning, chunking, retrieval."""
import logging
import shutil

import pytest

from govassist import config, ingest
from tests.conftest import FIXTURES


# ---- cleaning / chunking (pure functions) ------------------------------------------
def test_clean_markdown_strips_noise_and_normalises_whitespace():
    raw = "<!-- c -->\n# T\n\nSome **bold**   text [link](http://x.y) `code`.\n\n\n\n\nNext\t para"
    cleaned = ingest.clean_markdown(raw)
    assert "<!--" not in cleaned and "**" not in cleaned and "http" not in cleaned and "`" not in cleaned
    assert "Some bold text link code." in cleaned
    assert "\n\n\n" not in cleaned and "  " not in cleaned
    assert cleaned.startswith("# T")


def test_front_matter_is_parsed_and_removed():
    meta, body = ingest.parse_front_matter("---\ntitle: X\ndoc_type: adr\n---\n# H\ntext")
    assert meta == {"title": "X", "doc_type": "adr"}
    assert body.startswith("# H")


def test_chunks_are_heading_aware_bounded_and_never_empty():
    long_para = " ".join(["word"] * 600)  # ~3000 chars
    text = f"# Doc\n\nIntro.\n\n## Section A\n\n{long_para}\n\n## Empty\n\n## Section B\n\nShort body."
    chunks = ingest.build_chunks(text, source="d.md", doc_type="adr", title="Doc")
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
    chunks = ingest.chunk_text(para, 600, 80)
    assert len(chunks) >= 3
    for a, b in zip(chunks, chunks[1:]):
        tail = a[-40:]
        assert tail.split()[-1] in b.split()[:20]


# ---- USR-001-01/AC-1: build index, summary, idempotency ----------------------------
def test_ingest_cli_prints_summary_and_is_idempotent(tmp_path, capsys):
    chroma = tmp_path / ".chroma"
    assert ingest.main(["--chroma-dir", str(chroma)]) == 0
    out = capsys.readouterr().out
    first = ingest.get_client(chroma).get_collection(config.COLLECTION_NAME).count()
    assert "documents" in out and "chunks" in out and str(first) in out
    assert chroma.exists()

    assert ingest.main(["--chroma-dir", str(chroma)]) == 0
    second = ingest.get_client(chroma).get_collection(config.COLLECTION_NAME).count()
    assert first == second > 0


def test_sample_kb_has_15_to_30_docs_and_valid_chunks(sample_index):
    summary = sample_index["summary"]
    assert 15 <= summary["documents"] <= 30
    assert summary["skipped"] == 0
    assert set(summary["per_type"]) == {"adr", "runbook", "policy"}
    coll = ingest.get_client(sample_index["path"]).get_collection(config.COLLECTION_NAME)
    data = coll.get()
    assert all(d.strip() and len(d) <= config.CHUNK_MAX_CHARS for d in data["documents"])


def test_demo_kb_files_exist():
    names = {p.name for p in config.kb_dir().glob("**/*.md")}
    for required in ("data-residency-policy.md", "ai-governance-policy.md", "security-baseline-policy.md",
                     "adr-007-self-hosted-models.md", "adr-012-eu-hosting-default.md",
                     "rb-data-exposure-incident.md"):
        assert required in names


# ---- USR-001-01/AC-2: retrieval with metadata ----------------------------------------
def test_search_returns_data_residency_policy_with_metadata(sample_index):
    results = ingest.search("Which region may we host customer data in?", k=4, chroma_dir=sample_index["path"])
    assert len(results) == 4
    top_sources = [r["metadata"]["source"] for r in results]
    assert "data-residency-policy.md" in top_sources
    assert top_sources[0] == "data-residency-policy.md"
    for r in results:
        assert set(r["metadata"]) >= {"source", "doc_type", "title", "section"}
        assert r["metadata"]["doc_type"] in {"adr", "runbook", "policy"}
        assert isinstance(r["distance"], float) and r["text"]
    assert [r["distance"] for r in results] == sorted(r["distance"] for r in results)


def test_search_without_index_raises_clear_error(tmp_path):
    with pytest.raises(ingest.IndexNotBuiltError, match="govassist.ingest"):
        ingest.search("x", chroma_dir=tmp_path / "nothing")


# ---- USR-001-01/AC-3: bad files are skipped -----------------------------------------
def test_empty_and_unreadable_files_are_skipped_with_warning(tmp_path, caplog):
    kb = tmp_path / "kb" / "policies"
    kb.mkdir(parents=True)
    for name in ("valid_a.md", "valid_b.md", "valid_c.md"):
        shutil.copy(FIXTURES / name, kb / name)
    (kb / "empty.md").write_bytes(b"")
    (kb / "locked.md").write_bytes(b"\xff\xfe\x00\x80 not utf-8 \xc3\x28")  # unreadable as text

    with caplog.at_level(logging.WARNING, logger="govassist.ingest"):
        summary = ingest.ingest(tmp_path / "kb", tmp_path / "chroma")

    assert summary["documents"] == 3 and summary["skipped"] == 2
    warned = " ".join(r.message for r in caplog.records if r.levelno == logging.WARNING)
    assert "empty.md" in warned and "locked.md" in warned
    coll = ingest.get_client(tmp_path / "chroma").get_collection(config.COLLECTION_NAME)
    sources = {m["source"] for m in coll.get()["metadatas"]}
    assert sources == {"valid_a.md", "valid_b.md", "valid_c.md"}


def test_metadata_title_and_doc_type_from_front_matter_and_folder(tmp_path):
    kb = tmp_path / "kb"
    (kb / "policies").mkdir(parents=True)
    (kb / "adr").mkdir()
    shutil.copy(FIXTURES / "valid_a.md", kb / "policies" / "valid_a.md")
    shutil.copy(FIXTURES / "valid_b.md", kb / "adr" / "valid_b.md")
    ingest.ingest(kb, tmp_path / "c")
    metas = ingest.get_client(tmp_path / "c").get_collection(config.COLLECTION_NAME).get()["metadatas"]
    a = [m for m in metas if m["source"] == "valid_a.md"]
    b = [m for m in metas if m["source"] == "valid_b.md"]
    assert {m["doc_type"] for m in a} == {"policy"} and {m["title"] for m in a} == {"Alpha Policy"}
    assert {m["doc_type"] for m in b} == {"adr"} and {m["title"] for m in b} == {"Beta Decision"}
    assert "Storage rules" in {m["section"] for m in a}
