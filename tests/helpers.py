"""Constants shared by the test files of every package (import as ``tests.helpers``)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # the repository root
KB_DIR = ROOT / "data" / "kb"
DEMO_QUESTION = (
    "We plan to host a customer-data chatbot in a non-EU region using a third-party model: "
    "which ADRs, security policies and incident runbooks apply?"
)
