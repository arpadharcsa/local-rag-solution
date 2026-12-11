"""The ingestion summary counts each file outcome once (govassist.ingest.pipeline.IngestSummary)."""

from govassist.ingest import pipeline


def test_summary_counts_an_indexed_file_as_a_document_of_its_type():
    summary = pipeline.IngestSummary()
    summary.record(pipeline.FileOutcome(pipeline.FileStatus.ADDED, "adr"))
    summary.record(pipeline.FileOutcome(pipeline.FileStatus.UNCHANGED, "adr"))
    assert (summary.added, summary.unchanged, summary.documents, summary.per_type) == (1, 1, 2, {"adr": 2})


def test_summary_counts_a_skipped_file_only_as_skipped():
    summary = pipeline.IngestSummary()
    summary.record(pipeline.FileOutcome(pipeline.FileStatus.SKIPPED))
    assert (summary.skipped, summary.documents, summary.per_type) == (1, 0, {})
