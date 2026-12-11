"""Environment settings: valid values are read, unusable ones fail loudly with the variable's name."""

import pytest

from govassist.core import config
from govassist.core.config import ConfigError


@pytest.mark.parametrize(
    "name, raw, read",
    [
        ("GRADE_MAX_DISTANCE", "abc", config.llm_grade_max_distance),
        ("GRADE_MAX_DISTANCE", "3", config.llm_grade_max_distance),
        ("GRADE_MODE", "perchunk", config.grade_mode),
        ("MAX_REWRITES", "9", config.max_rewrites),
        ("MAX_REWRITES", "1.5", config.max_rewrites),
        ("LLM_REQUEST_TIMEOUT", "soon", config.llm_request_timeout),
    ],
)
def test_an_unusable_value_raises_a_config_error_naming_the_variable(monkeypatch, name, raw, read):
    monkeypatch.setenv(name, raw)

    with pytest.raises(ConfigError, match=name):
        read()


@pytest.mark.parametrize(
    "name, raw, read, expected",
    [
        ("GRADE_MODE", " Per_Chunk ", config.grade_mode, "per_chunk"),
        ("MAX_REWRITES", "0", config.max_rewrites, 0),
        ("LLM_REQUEST_TIMEOUT", "30", config.llm_request_timeout, 30.0),
    ],
)
def test_a_valid_value_is_read(monkeypatch, name, raw, read, expected):
    monkeypatch.setenv(name, raw)

    assert read() == expected


@pytest.mark.parametrize(
    "name, read, expected",
    [
        ("GRADE_MODE", config.grade_mode, "batch"),
        ("MAX_REWRITES", config.max_rewrites, config.MAX_REWRITES),
        ("LLM_REQUEST_TIMEOUT", config.llm_request_timeout, config.DEFAULT_LLM_REQUEST_TIMEOUT_SECONDS),
    ],
)
def test_an_unset_value_reads_as_the_default(monkeypatch, name, read, expected):
    monkeypatch.delenv(name, raising=False)

    assert read() == expected


def test_switches_default_on_and_verify_judge_defaults_off(monkeypatch):
    for name in ("DECOMPOSE", "VERIFY_JUDGE"):
        monkeypatch.delenv(name, raising=False)

    assert config.decompose_enabled() is True
    assert config.verify_judge_enabled() is False


@pytest.mark.parametrize("raw", ["0", "false", "OFF", " no "])
def test_any_off_word_turns_a_switch_off(monkeypatch, raw):
    monkeypatch.setenv("DECOMPOSE", raw)

    assert config.decompose_enabled() is False


@pytest.mark.parametrize(
    "raw, expected",
    [
        (None, 0.75),
        ("0.5", 0.5),
        ("off", None),
        ("0", None),
        ("0.0", None),
    ],
)
def test_grade_max_distance_setting(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("GRADE_MAX_DISTANCE", raising=False)
    else:
        monkeypatch.setenv("GRADE_MAX_DISTANCE", raw)
    assert config.llm_grade_max_distance() == expected
