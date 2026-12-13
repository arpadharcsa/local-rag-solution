"""The file-format loaders (govassist.ingest.loaders)."""

import pytest

from govassist.core import config
from govassist.ingest import loaders


def test_every_kb_file_suffix_has_a_loader():
    """The API recognises a cited file by these suffixes, so a new loader must be listed there too."""
    assert set(loaders.LOADERS) == set(config.KB_FILE_SUFFIXES)


def test_loader_is_picked_by_suffix_case_insensitively():
    assert loaders.loader_for("policies/a.MD") is loaders.LOADERS[".md"]


def test_a_file_without_a_loader_gets_none():
    assert loaders.loader_for("policies/a.docx") is None


def test_text_is_decoded_as_utf8():
    assert loaders.loader_for("a.txt")("Zürich – EU".encode()) == "Zürich – EU"


def test_text_that_is_not_utf8_raises():
    with pytest.raises(UnicodeDecodeError):
        loaders.loader_for("a.md")(b"\xff\xfe\x80")
