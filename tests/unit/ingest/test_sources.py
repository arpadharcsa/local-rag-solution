"""The document sources (govassist.ingest.sources)."""

from govassist.ingest.sources import LocalFolderSource


def test_local_folder_lists_every_file_as_a_sorted_relative_posix_path(tmp_path):
    (tmp_path / "policies" / "eu").mkdir(parents=True)
    (tmp_path / "policies" / "eu" / "b.md").write_text("b")
    (tmp_path / "adr.md").write_text("a")
    (tmp_path / "empty_folder").mkdir()

    assert list(LocalFolderSource(tmp_path).paths()) == ["adr.md", "policies/eu/b.md"]


def test_local_folder_reads_a_listed_file_as_bytes(tmp_path):
    (tmp_path / "policies").mkdir()
    (tmp_path / "policies" / "a.md").write_bytes(b"# A\n")

    assert LocalFolderSource(tmp_path).read_bytes("policies/a.md") == b"# A\n"
