"""The document loaders (govassist.ingest.documents)."""

from govassist.core import config
from govassist.ingest import documents


def test_every_kb_file_suffix_has_a_loader():
    """The API recognises a cited file by these suffixes, so a new loader must be listed there too."""
    assert set(documents.LOADERS) == set(config.KB_FILE_SUFFIXES)
