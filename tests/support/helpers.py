"""Constants and helpers shared by every test file (import as ``tests.support.helpers``)."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # the repository root
KB_DIR = ROOT / "data" / "kb"
RULES_FILE = ROOT / "data" / "rules" / "compliance-rules.yaml"
DEMO_QUESTION = (
    "We plan to host a customer-data chatbot in a non-EU region using a third-party model: "
    "which ADRs, security policies and incident runbooks apply?"
)


def collect[T](events: AsyncIterator[T]) -> list[T]:
    """Every item of an async iterator such as ``workflow.stream()``, run to the end."""

    async def drain() -> list[T]:
        return [event async for event in events]

    return asyncio.run(drain())
