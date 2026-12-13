"""``python -m govassist.ingest [--full]``: update (or rebuild) the index and print a summary."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from govassist.core import config

from .pipeline import STAGES, IngestSummary, ingest

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    """Run one ingestion with the command-line options and print what it did."""
    parser = argparse.ArgumentParser(description="Build the local knowledge-base vector index.")
    parser.add_argument("--kb-dir", default=None, help="knowledge-base folder (default: data/kb)")
    parser.add_argument("--chroma-dir", default=None, help="index folder (default: ./.chroma)")
    parser.add_argument("--full", action="store_true", help="drop and rebuild the whole index")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logger.info("Settings: %s", config.get_settings().model_dump_json())

    summary = ingest(args.kb_dir, args.chroma_dir, full=args.full)
    print(format_summary(summary, args.chroma_dir or config.get_settings().chroma_dir))
    return 0


def format_summary(summary: IngestSummary, chroma_dir: Path | str) -> str:
    """Two lines: what is in the index now and what this run changed; how long each stage took."""
    types = ", ".join(f"{doc_type}={count}" for doc_type, count in sorted(summary.per_type.items())) or "none"
    how = "rebuilt" if summary.rebuilt else "updated"
    return (
        f"Ingested {summary.documents} documents ({types}); "
        f"skipped {summary.skipped}; {summary.chunks} chunks indexed "
        f"into collection '{config.COLLECTION_NAME}' at {chroma_dir} "
        f"({how}: {summary.added} chunks added, {summary.unchanged} unchanged, {summary.removed} removed)\n"
        f"{format_stages(summary.seconds)}"
    )


def format_stages(seconds: dict[str, float]) -> str:
    """``Stages: open 2.10 s, discover 0.01 s, ..., total 10.33 s``."""
    timings = ", ".join(f"{stage.replace('_', '+')} {seconds.get(stage, 0.0):.2f} s" for stage in STAGES)
    return f"Stages: {timings}"
