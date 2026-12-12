r"""The LLM's system prompts: one ``<kind>.md`` file per :data:`PromptKind`, plus its output cap.

A file holds exactly the text the model gets as its system message, so a line break in the
file is a line break in the prompt: keep a paragraph on one line. The scores in ``reports/eval/``
were measured with these texts; run the evaluation again after changing one.

The caller sends plain data as the human message. What each kind is sent, and what it answers:

* ``grade``          ``"Question: ...\nChunk (...): ..."``  -> ``"yes"`` / ``"no"``
* ``grade_batch``    ``"Question: ...\n\nChunk 1 (...): ...\n\nChunk 2 ..."`` -> JSON list of
                     ``"yes"`` / ``"no"``, one per chunk, in order
* ``rewrite``        the current search query         -> a better query (text)
* ``decompose``      the user question                -> JSON list of 1-4 sub-task strings
* ``extract_params`` the user question                -> JSON object with ``data_type``,
                     ``hosting_region``, ``model_type``, ``scenario`` (``null`` when not determinable)
* ``answer``         the retrieved chunks and the compliance result -> the answer (text)
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, NamedTuple

PromptKind = Literal["grade", "grade_batch", "rewrite", "decompose", "extract_params", "answer"]

# Most tokens the model may generate per kind. Without a cap a small model can loop: llama3.2:3b
# once generated ~29k tokens (13 minutes) for one call, and the request timeout never fired
# because the stream kept producing tokens.
MAX_TOKENS: dict[PromptKind, int] = {
    "grade": 5,
    "grade_batch": 64,  # a JSON list of one "yes"/"no" per chunk
    "rewrite": 64,
    "decompose": 256,
    "extract_params": 128,
    "answer": 700,
}


class PromptSpec(NamedTuple):
    """How the LLM client asks for one prompt kind."""

    system: str  # the instructions; callers pass plain data as the human message
    max_tokens: int


def _read_system_prompt(kind: PromptKind) -> str:
    return Path(__file__).with_name(f"{kind}.md").read_text(encoding="utf-8").strip()


PROMPTS: dict[PromptKind, PromptSpec] = {
    kind: PromptSpec(system=_read_system_prompt(kind), max_tokens=cap) for kind, cap in MAX_TOKENS.items()
}
