"""USR-001-01: ingestion into a real Chroma index and retrieval from it (embedding model loaded)."""

import logging
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from govassist.core import config, store
from govassist.ingest import cli, pipeline
from tests.support.helpers import ROOT

FIXTURES = Path(__file__).parent / "fixtures"


# ---- USR-001-01/AC-1: build index, summary, idempotency ----------------------------
def test_ingest_cli_prints_summary_and_is_idempotent(tmp_path, capsys):
    chroma = tmp_path / ".chroma"
    assert cli.main(["--chroma-dir", str(chroma)]) == 0
    out = capsys.readouterr().out
    first = store.get_client(chroma).get_collection(config.COLLECTION_NAME).count()
    assert "documents" in out and "chunks" in out and str(first) in out
    assert chroma.exists()

    assert cli.main(["--chroma-dir", str(chroma)]) == 0
    second = store.get_client(chroma).get_collection(config.COLLECTION_NAME).count()
    assert first == second > 0


def test_sample_kb_has_15_to_30_docs_and_valid_chunks(sample_index):
    summary = sample_index["summary"]
    assert 15 <= summary.documents <= 30
    assert summary.skipped == 0
    assert set(summary.per_type) == {"adr", "runbook", "policy"}
    coll = store.get_client(sample_index["path"]).get_collection(config.COLLECTION_NAME)
    data = coll.get()
    assert all(d.strip() and len(d) <= config.CHUNK_MAX_CHARS for d in data["documents"])


def test_demo_kb_files_exist():
    names = {p.name for p in config.get_settings().kb_dir.glob("**/*.md")}
    for required in (
        "data-residency-policy.md",
        "ai-governance-policy.md",
        "security-baseline-policy.md",
        "adr-007-self-hosted-models.md",
        "adr-012-eu-hosting-default.md",
        "rb-data-exposure-incident.md",
    ):
        assert required in names


# ---- USR-001-01/AC-2: retrieval with metadata ----------------------------------------
def test_search_returns_data_residency_policy_with_metadata(sample_index):
    results = store.search("Which region may we host customer data in?", k=4, chroma_dir=sample_index["path"])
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
    with pytest.raises(store.IndexNotBuiltError, match="govassist.ingest"):
        store.search("x", chroma_dir=tmp_path / "nothing")


# ---- USR-001-01/AC-3: bad files are skipped -----------------------------------------
def test_empty_and_unreadable_files_are_skipped_with_warning(tmp_path, caplog):
    kb = tmp_path / "kb" / "policies"
    kb.mkdir(parents=True)
    for name in ("valid_a.md", "valid_b.md", "valid_c.md"):
        shutil.copy(FIXTURES / name, kb / name)
    (kb / "empty.md").write_bytes(b"")
    (kb / "locked.md").write_bytes(b"\xff\xfe\x00\x80 not utf-8 \xc3\x28")  # unreadable as text

    with caplog.at_level(logging.WARNING, logger="govassist.ingest"):
        summary = pipeline.ingest(tmp_path / "kb", tmp_path / "chroma")

    assert summary.documents == 3 and summary.skipped == 2
    warned = " ".join(r.message for r in caplog.records if r.levelno == logging.WARNING)
    assert "empty.md" in warned and "locked.md" in warned
    coll = store.get_client(tmp_path / "chroma").get_collection(config.COLLECTION_NAME)
    sources = {m["source"] for m in coll.get()["metadatas"]}
    assert sources == {"valid_a.md", "valid_b.md", "valid_c.md"}


def test_metadata_title_and_doc_type_from_front_matter_and_folder(tmp_path):
    kb = tmp_path / "kb"
    (kb / "policies").mkdir(parents=True)
    (kb / "adr").mkdir()
    shutil.copy(FIXTURES / "valid_a.md", kb / "policies" / "valid_a.md")
    shutil.copy(FIXTURES / "valid_b.md", kb / "adr" / "valid_b.md")
    pipeline.ingest(kb, tmp_path / "c")
    metas = store.get_client(tmp_path / "c").get_collection(config.COLLECTION_NAME).get()["metadatas"]
    a = [m for m in metas if m["source"] == "valid_a.md"]
    b = [m for m in metas if m["source"] == "valid_b.md"]
    assert {m["doc_type"] for m in a} == {"policy"} and {m["title"] for m in a} == {"Alpha Policy"}
    assert {m["doc_type"] for m in b} == {"adr"} and {m["title"] for m in b} == {"Beta Decision"}
    assert "Storage rules" in {m["section"] for m in a}


# ---- cold-start race (load-test finding): concurrent first queries ------------------
# The race is in Chroma's process-wide first initialisation, which this pytest process
# has already done (sample_index), so the check runs in a fresh interpreter: the same
# cold start the load test and a just-started Streamlit server have.
_RACE_SCRIPT = """
import sys, threading
from govassist.core import store
n, errors = 8, []
barrier = threading.Barrier(n)
def work():
    barrier.wait()
    try:
        if not store.search("Which region may we host customer data in?", chroma_dir=sys.argv[1]):
            errors.append("no results")
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
threads = [threading.Thread(target=work) for _ in range(n)]
for t in threads: t.start()
for t in threads: t.join()
print("ERRORS", len(errors), errors[:3])
"""


def test_concurrent_first_searches_in_a_cold_process_all_succeed(sample_index):
    # Several rounds, because a race does not show on every attempt (it did 3 of 3 before the fix).
    for _ in range(3):
        proc = subprocess.run(
            [sys.executable, "-c", _RACE_SCRIPT, str(sample_index["path"])],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert proc.returncode == 0, proc.stderr[-2000:]
        assert "ERRORS 0 []" in proc.stdout, proc.stdout


def test_concurrent_get_client_calls_share_one_client(tmp_path):
    barrier = threading.Barrier(8)
    clients = []

    def work() -> None:
        barrier.wait()
        clients.append(store.get_client(tmp_path / "shared"))

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert len(clients) == 8 and len({id(c) for c in clients}) == 1


def test_warm_up_opens_the_index_and_reports_its_duration(sample_index, tmp_path):
    cold = tmp_path / "cold"
    shutil.copytree(sample_index["path"], cold)
    seconds = store.warm_up(cold)
    assert seconds >= 0
    assert str(cold) in store._CLIENTS  # the client is open before the first real query


def test_warm_up_without_an_index_only_loads_the_model(tmp_path):
    assert store.warm_up(tmp_path / "nothing") >= 0  # no IndexNotBuiltError
    assert store._EMBEDDINGS is not None


# ---- incremental ingestion: only new, changed and removed files ----------------------
def _kb(tmp_path):
    kb = tmp_path / "kb" / "policies"
    kb.mkdir(parents=True)
    for name in ("valid_a.md", "valid_b.md", "valid_c.md"):
        shutil.copy(FIXTURES / name, kb / name)
    return tmp_path / "kb", kb


def _count_embeds(monkeypatch):
    from langchain_huggingface import HuggingFaceEmbeddings

    embedded = []
    real = HuggingFaceEmbeddings.embed_documents
    monkeypatch.setattr(
        HuggingFaceEmbeddings, "embed_documents", lambda self, texts: embedded.extend(texts) or real(self, texts)
    )
    return embedded


def _sources(chroma):
    coll = store.get_client(chroma).get_collection(config.COLLECTION_NAME)
    return sorted({m["source"] for m in coll.get()["metadatas"]})


def test_a_rerun_with_nothing_changed_embeds_nothing(tmp_path, monkeypatch):
    kb_root, _ = _kb(tmp_path)
    first = pipeline.ingest(kb_root, tmp_path / "c")
    assert first.rebuilt and first.added == first.chunks > 0
    embedded = _count_embeds(monkeypatch)
    again = pipeline.ingest(kb_root, tmp_path / "c")
    assert embedded == []
    assert (again.rebuilt, again.unchanged, again.added, again.removed) == (False, first.chunks, 0, 0)
    assert again.chunks == first.chunks and again.documents == 3 and again.per_type == {"policy": 3}


def test_changed_added_and_removed_files_are_the_only_work(tmp_path, monkeypatch):
    kb_root, kb = _kb(tmp_path)
    pipeline.ingest(kb_root, tmp_path / "c")
    (kb / "valid_a.md").write_text("# Alpha Policy\n\nRewritten: data stays in eu-central.\n", encoding="utf-8")
    (kb / "valid_c.md").unlink()
    (kb / "new.md").write_text("# New Policy\n\nA brand new rule about backups.\n", encoding="utf-8")
    embedded = _count_embeds(monkeypatch)

    summary = pipeline.ingest(kb_root, tmp_path / "c")

    assert summary.added == 2  # one chunk each for the rewritten and the new file
    assert summary.removed >= 2 and summary.unchanged > 0  # old valid_a and valid_c chunks; valid_b kept
    assert len(embedded) == 2 and all("Rewritten" in t or "brand new" in t for t in embedded)
    assert _sources(tmp_path / "c") == ["new.md", "valid_a.md", "valid_b.md"]
    hits = store.search("Which region does the alpha policy require?", k=1, chroma_dir=tmp_path / "c")
    assert "Rewritten" in hits[0]["text"]  # the old version's chunks are gone


def test_a_file_that_becomes_empty_is_removed_from_the_index(tmp_path):
    kb_root, kb = _kb(tmp_path)
    pipeline.ingest(kb_root, tmp_path / "c")
    (kb / "valid_b.md").write_text("", encoding="utf-8")
    summary = pipeline.ingest(kb_root, tmp_path / "c")
    assert summary.skipped == 1 and summary.removed >= 1
    assert "valid_b.md" not in _sources(tmp_path / "c")


def test_a_different_chunking_setup_rebuilds_the_index(tmp_path, monkeypatch):
    kb_root, _ = _kb(tmp_path)
    pipeline.ingest(kb_root, tmp_path / "c")
    monkeypatch.setattr(config, "CHUNK_MAX_CHARS", 400)
    summary = pipeline.ingest(kb_root, tmp_path / "c")
    assert summary.rebuilt and summary.added == summary.chunks and summary.unchanged == 0


def test_full_flag_rebuilds_even_when_nothing_changed(tmp_path, capsys):
    kb_root, _ = _kb(tmp_path)
    args = ["--kb-dir", str(kb_root), "--chroma-dir", str(tmp_path / "c")]
    cli.main(args)
    first = pipeline.ingest(kb_root, tmp_path / "c").chunks
    capsys.readouterr()
    cli.main(args)
    assert f"updated: 0 chunks added, {first} unchanged, 0 removed" in capsys.readouterr().out
    cli.main(args + ["--full"])
    assert f"rebuilt: {first} chunks added, 0 unchanged, 0 removed" in capsys.readouterr().out


def test_chunks_carry_their_path_under_the_kb_folder(tmp_path):
    kb_root, _ = _kb(tmp_path)
    pipeline.ingest(kb_root, tmp_path / "c")
    metas = store.get_client(tmp_path / "c").get_collection(config.COLLECTION_NAME).get()["metadatas"]
    a = [m for m in metas if m["source"] == "valid_a.md"]
    assert {m["path"] for m in a} == {"policies/valid_a.md"}


# ---- loaders: Markdown, plain text, PDF ----------------------------------------------
def test_plain_text_and_pdf_files_are_ingested(tmp_path, minimal_pdf):
    kb = tmp_path / "kb" / "policies"
    kb.mkdir(parents=True)
    (kb / "notes.txt").write_text("Laptops are encrypted with full-disk encryption.\n", encoding="utf-8")
    (kb / "backup.pdf").write_bytes(
        minimal_pdf(["Backups are kept for 35 days.", "Restores are tested every quarter."], title="Backup Policy")
    )
    (kb / "ignored.docx").write_bytes(b"no loader for this")

    summary = pipeline.ingest(tmp_path / "kb", tmp_path / "c")

    assert summary.documents == 2 and summary.skipped == 0
    hits = store.search("How often are restores tested?", k=1, chroma_dir=tmp_path / "c")
    meta = hits[0]["metadata"]
    assert (meta["source"], meta["title"], meta["section"]) == ("backup.pdf", "Backup Policy", "Page 2")
    assert "every quarter" in hits[0]["text"]
    txt = store.search("laptop encryption", k=1, chroma_dir=tmp_path / "c")[0]["metadata"]
    assert txt["source"] == "notes.txt" and txt["doc_type"] == "policy"


def test_a_corrupt_pdf_is_skipped_with_a_warning(tmp_path, caplog):
    kb = tmp_path / "kb" / "policies"
    kb.mkdir(parents=True)
    shutil.copy(FIXTURES / "valid_a.md", kb / "valid_a.md")
    (kb / "broken.pdf").write_bytes(b"%PDF-1.4 this is not really a pdf")
    with caplog.at_level(logging.WARNING, logger="govassist.ingest"):
        summary = pipeline.ingest(tmp_path / "kb", tmp_path / "c")
    assert summary.documents == 1 and summary.skipped == 1
    assert any("broken.pdf" in r.message for r in caplog.records)
