"""USR-001-01: Markdown cleaning and front matter (govassist.ingest.markdown)."""

from govassist.ingest import markdown


def test_clean_markdown_strips_noise_and_normalises_whitespace():
    raw = "<!-- c -->\n# T\n\nSome **bold**   text [link](http://x.y) `code`.\n\n\n\n\nNext\t para"
    cleaned = markdown.clean_markdown(raw)
    assert "<!--" not in cleaned and "**" not in cleaned and "http" not in cleaned and "`" not in cleaned
    assert "Some bold text link code." in cleaned
    assert "\n\n\n" not in cleaned and "  " not in cleaned
    assert cleaned.startswith("# T")


def test_front_matter_is_parsed_and_removed():
    meta, body = markdown.parse_front_matter("---\ntitle: X\ndoc_type: adr\n---\n# H\ntext")
    assert meta == {"title": "X", "doc_type": "adr"}
    assert body.startswith("# H")


def test_front_matter_that_is_not_a_mapping_is_ignored_and_removed():
    meta, body = markdown.parse_front_matter("---\n- just\n- a list\n---\n# H\ntext")
    assert meta == {}
    assert body.startswith("# H")


def test_invalid_yaml_front_matter_is_ignored():
    meta, _ = markdown.parse_front_matter("---\ntitle: [unclosed\n---\n# H\ntext")
    assert meta == {}
