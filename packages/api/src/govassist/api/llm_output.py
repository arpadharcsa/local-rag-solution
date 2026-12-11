"""Reading the free-text answers of an LLM: an embedded JSON value, or a yes/no verdict.

Small models wrap JSON in prose ("Here you go: [...]") and answer yes/no questions with a
sentence, so every caller that parses model output goes through these two functions.
"""

from __future__ import annotations

import json

_DECODER = json.JSONDecoder()


def first_json_value(raw: str, opening: str) -> object | None:
    """The first JSON value in ``raw`` that starts with ``opening`` (``[`` or ``{``).

    Text before and after the value is ignored. ``None`` when there is no such value or it
    is not valid JSON.
    """
    start = raw.find(opening)
    if start == -1:
        return None
    try:
        value, _ = _DECODER.raw_decode(raw, start)
    except ValueError:
        return None
    return value


def is_yes(raw: str) -> bool:
    """True when the model's answer starts with "yes" (case and surrounding space ignored)."""
    return raw.strip().lower().startswith("yes")
