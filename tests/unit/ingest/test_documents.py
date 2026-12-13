"""Document metadata and cleaning (govassist.ingest.documents)."""

from govassist.core import config
from govassist.ingest.documents import prepare_document


def test_front_matter_gives_title_and_doc_type_and_is_removed_from_the_body():
    metadata, body = prepare_document("policies/a.md", "---\ntitle: Alpha\ndoc_type: ADR\n---\n# Heading\n\nText")

    assert metadata == {"source": "a.md", "doc_type": "adr", "title": "Alpha", "path": "policies/a.md"}
    assert body == "# Heading\n\nText"


def test_title_falls_back_to_the_first_h1():
    metadata, _ = prepare_document("a.md", "Intro\n\n## Not this\n\n# Beta Decision\n\nText")

    assert metadata["title"] == "Beta Decision"


def test_title_falls_back_to_the_file_name():
    metadata, _ = prepare_document("runbooks/restore-backups.txt", "Just text.")

    assert metadata["title"] == "restore backups"


def test_doc_type_comes_from_the_top_folder():
    metadata, _ = prepare_document("runbooks/eu/r.md", "Text")

    assert metadata["doc_type"] == "runbook"


def test_doc_type_defaults_outside_a_known_folder():
    metadata, _ = prepare_document("misc/r.md", "Text")

    assert metadata["doc_type"] == config.DEFAULT_DOC_TYPE


def test_body_is_cleaned_of_markup_noise():
    _, body = prepare_document("a.md", "# T\n\nSome **bold** [link](http://x.y)")

    assert body == "# T\n\nSome bold link"
