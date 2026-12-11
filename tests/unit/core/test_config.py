"""Settings: valid values are read, unusable ones fail loudly with the variable's name."""

import pytest

from govassist.core import config
from govassist.core.config import ConfigError


@pytest.mark.parametrize(
    "name, raw",
    [
        ("GOVASSIST_GRADE_MAX_DISTANCE", "abc"),
        ("GOVASSIST_GRADE_MAX_DISTANCE", "3"),
        ("GOVASSIST_GRADE_MODE", "perchunk"),
        ("GOVASSIST_MAX_REWRITES", "9"),
        ("GOVASSIST_MAX_REWRITES", "1.5"),
        ("GOVASSIST_LLM_REQUEST_TIMEOUT", "soon"),
        ("GOVASSIST_DECOMPOSE", "maybe"),
    ],
)
def test_an_unusable_value_raises_a_config_error_naming_the_variable(monkeypatch, name, raw):
    monkeypatch.setenv(name, raw)

    with pytest.raises(ConfigError, match=name):
        config.get_settings()


@pytest.mark.parametrize(
    "name, raw, field, expected",
    [
        ("GOVASSIST_GRADE_MODE", " Per_Chunk ", "grade_mode", "per_chunk"),
        ("GOVASSIST_MAX_REWRITES", "0", "max_rewrites", 0),
        ("GOVASSIST_LLM_REQUEST_TIMEOUT", "30", "llm_request_timeout", 30.0),
        ("GOVASSIST_OLLAMA_BASE_URL", "http://ollama:11434/", "ollama_base_url", "http://ollama:11434"),
    ],
)
def test_a_valid_value_is_read(monkeypatch, name, raw, field, expected):
    monkeypatch.setenv(name, raw)

    assert getattr(config.get_settings(), field) == expected


@pytest.mark.parametrize(
    "name, field, expected",
    [
        ("GOVASSIST_GRADE_MODE", "grade_mode", "batch"),
        ("GOVASSIST_MAX_REWRITES", "max_rewrites", 2),
        ("GOVASSIST_LLM_REQUEST_TIMEOUT", "llm_request_timeout", 120.0),
        ("GOVASSIST_LLM_MODEL", "llm_model", "llama3.2:3b"),
    ],
)
def test_an_unset_value_reads_as_the_default(monkeypatch, name, field, expected):
    monkeypatch.delenv(name, raising=False)

    assert getattr(config.get_settings(), field) == expected


def test_a_blank_value_reads_as_the_default(monkeypatch):
    monkeypatch.setenv("GOVASSIST_MAX_REWRITES", "   ")

    assert config.get_settings().max_rewrites == 2


def test_switches_default_on_and_verify_judge_defaults_off(monkeypatch):
    for name in ("GOVASSIST_DECOMPOSE", "GOVASSIST_VERIFY_JUDGE"):
        monkeypatch.delenv(name, raising=False)

    settings = config.get_settings()

    assert settings.decompose is True
    assert settings.verify_judge is False


@pytest.mark.parametrize("raw", ["0", "false", "OFF", " no "])
def test_any_off_word_turns_a_switch_off(monkeypatch, raw):
    monkeypatch.setenv("GOVASSIST_DECOMPOSE", raw)

    assert config.get_settings().decompose is False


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
        monkeypatch.delenv("GOVASSIST_GRADE_MAX_DISTANCE", raising=False)
    else:
        monkeypatch.setenv("GOVASSIST_GRADE_MAX_DISTANCE", raw)

    assert config.get_settings().grade_max_distance == expected


def test_a_value_in_the_dotenv_file_is_read(monkeypatch, tmp_path):
    dotenv = tmp_path / ".env"
    dotenv.write_text("GOVASSIST_GRADE_MODE=per_chunk\nOLLAMA_NUM_PARALLEL=4\n")
    monkeypatch.setitem(config.Settings.model_config, "env_file", dotenv)
    monkeypatch.delenv("GOVASSIST_GRADE_MODE", raising=False)

    assert config.get_settings().grade_mode == "per_chunk"


def test_an_environment_variable_wins_over_the_dotenv_file(monkeypatch, tmp_path):
    dotenv = tmp_path / ".env"
    dotenv.write_text("GOVASSIST_MAX_REWRITES=4\n")
    monkeypatch.setitem(config.Settings.model_config, "env_file", dotenv)
    monkeypatch.setenv("GOVASSIST_MAX_REWRITES", "1")

    assert config.get_settings().max_rewrites == 1
