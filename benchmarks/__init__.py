"""Benchmarks that need the local model: the evaluation set (``eval``) and the Locust load test (``loadtest``).

Their committed results live under ``reports/``, apart from the code.
"""

from pathlib import Path

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
