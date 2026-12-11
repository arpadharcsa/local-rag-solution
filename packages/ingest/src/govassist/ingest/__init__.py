"""Knowledge-base ingestion: ``python -m govassist.ingest`` (see :mod:`govassist.ingest.pipeline`)."""
from .pipeline import ingest, main

__all__ = ["ingest", "main"]
