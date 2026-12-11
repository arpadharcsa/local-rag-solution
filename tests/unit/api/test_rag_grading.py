"""USR-001-02: parsing the LLM's batch grading answer (no index needed)."""

import pytest

from govassist.api.rag.graph import _parse_verdicts


@pytest.mark.parametrize(
    "raw, expected",
    [
        ('["yes", "No", "YES"]', [True, False, True]),
        ("[true, false, true]", [True, False, True]),
        ('Sure! ["no","no","yes"] hope it helps', [False, False, True]),
        ('["yes", "no"]', None),  # wrong length
        ('["yes", "maybe", "no"]', None),
        ("yes, no, yes", None),
    ],
)
def test_parse_verdicts(raw, expected):
    assert _parse_verdicts(raw, 3) == expected
