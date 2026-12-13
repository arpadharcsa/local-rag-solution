"""The ingestion summary printed by the command line (govassist.ingest.cli)."""

from govassist.ingest import cli
from govassist.ingest.pipeline import IngestSummary


def test_summary_reports_counts_and_seconds_per_stage():
    summary = IngestSummary(
        documents=2,
        per_type={"policy": 2},
        chunks=5,
        added=5,
        rebuilt=True,
        seconds={"open": 2.1, "discover": 0.01, "read": 0.4, "chunk": 0.12, "embed_write": 9.8, "total": 10.33},
    )

    text = cli.format_summary(summary, "/tmp/index")

    assert "Ingested 2 documents (policy=2)" in text
    assert "rebuilt: 5 chunks added, 0 unchanged, 0 removed" in text
    stages = "Stages: open 2.10 s, discover 0.01 s, read 0.40 s, chunk 0.12 s, embed+write 9.80 s, total 10.33 s"
    assert text.splitlines()[1] == stages
