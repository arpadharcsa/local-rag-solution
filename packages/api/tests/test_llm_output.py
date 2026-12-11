"""Reading LLM answers: the first embedded JSON value and yes/no verdicts."""

import pytest

from govassist.api.llm_output import first_json_value, is_yes


@pytest.mark.parametrize(
    "raw, opening, expected",
    [
        ('["a", "b"]', "[", ["a", "b"]),
        ('Here you go: ["yes", "no"] hope it helps', "[", ["yes", "no"]),
        ('["first"] and then ["second"]', "[", ["first"]),
        ('Sure. {"data_type": "public"}', "{", {"data_type": "public"}),
    ],
)
def test_the_first_json_value_is_found_inside_prose(raw, opening, expected):
    assert first_json_value(raw, opening) == expected


@pytest.mark.parametrize("raw", ["not json at all", "[unquoted, words]", ""])
def test_no_valid_json_value_reads_as_none(raw):
    assert first_json_value(raw, "[") is None


@pytest.mark.parametrize("raw, expected", [("yes", True), ("  Yes, it is.", True), ("no", False), ("maybe yes", False)])
def test_is_yes_reads_the_leading_word(raw, expected):
    assert is_yes(raw) is expected
