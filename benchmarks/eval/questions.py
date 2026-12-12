"""The evaluation set ``questions.yaml``: its format and its validation."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.yaml"
COMPLIANCE = "compliance"
OUT_OF_SCOPE = "out-of-scope"


class Question(BaseModel):
    """One evaluation item; ``questions.yaml`` explains the fields."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    category: Literal["single-topic", "multi-topic", "compliance", "out-of-scope"]
    reference: str = ""
    expected_sources: list[str] = []
    expected_verdict: Literal["pass", "fail"] | None = None
    expected_failed_rules: list[str] = []

    @model_validator(mode="after")
    def _expectations_fit_the_category(self) -> Self:
        if self.category == OUT_OF_SCOPE:
            if self.reference or self.expected_sources:
                raise ValueError(f"{self.id}: an out-of-scope question has no reference or expected sources")
        elif not (self.reference and self.expected_sources):
            raise ValueError(f"{self.id}: needs a reference and at least one expected source")
        if (self.category == COMPLIANCE) != (self.expected_verdict is not None):
            raise ValueError(f"{self.id}: expected_verdict is for compliance questions, and required there")
        return self


def load_questions(path: Path = QUESTIONS_PATH) -> list[Question]:
    """The evaluation items; raises ``ValueError`` describing every malformed one."""
    return TypeAdapter(list[Question]).validate_python(yaml.safe_load(path.read_text(encoding="utf-8")))
