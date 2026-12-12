"""Evaluation set, Ragas metrics and MLflow runs: ``python -m benchmarks.eval.run_eval``."""

import os

# Both packages report usage statistics by default. This project only talks to localhost, so
# opt out here: the package is initialised before any of its modules imports them.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
