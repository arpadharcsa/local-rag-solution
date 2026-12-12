"""The system prompts: one Markdown file per prompt kind."""

from pathlib import Path
from typing import get_args

from govassist.api import prompts


def test_there_is_exactly_one_prompt_file_per_prompt_kind():
    files = {path.stem for path in Path(prompts.__file__).parent.glob("*.md")}

    assert files == set(get_args(prompts.PromptKind)) == set(prompts.PROMPTS)


def test_every_system_prompt_has_text_and_no_surrounding_whitespace():
    for kind, spec in prompts.PROMPTS.items():
        assert spec.system, f"{kind}.md is empty"
        assert spec.system == spec.system.strip()
