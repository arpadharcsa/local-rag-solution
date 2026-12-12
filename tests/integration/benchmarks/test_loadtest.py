"""The Locust load test, run as the real command against a stand-in for the API.

In a subprocess because importing ``locust`` monkey-patches the standard library of the whole process.
"""

import csv
import json
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tests.support.helpers import ROOT

# As workflow.run returns it: the "decompose" node next to the LLM call it makes.
ANSWER = {
    "answer": "ok",
    "timings": {"decompose": 1.1, "llm.decompose": 1.0, "llm.answer": 6.0, "retrieval": 0.6},
    "call_counts": {"decompose": 1, "llm.decompose": 1, "llm.answer": 1, "retrieval": 3},
}


@pytest.fixture
def run_locust(tmp_path, monkeypatch):
    """Run the load test against an API that always gives ``status`` and ``body``."""
    # HTTPServer looks up its own host name when it starts, which takes half a minute on some machines.
    monkeypatch.setattr(socket, "getfqdn", lambda host: host)

    def run(status, body):
        questions = []

        class Api(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                questions.append(request["question"])
                payload = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Api) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            command = [sys.executable, "-m", "locust", "--host", f"http://127.0.0.1:{server.server_port}"]
            command += ["--html", str(tmp_path / "report.html"), "--csv", str(tmp_path / "report")]
            process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=60)
            server.shutdown()

        with (tmp_path / "report_stats.csv").open(encoding="utf-8") as file:
            rows = {row["Name"]: row for row in csv.DictReader(file)}
        return process, questions, rows

    return run


def test_load_test_sends_100_questions_and_reports_the_calls_inside_them(run_locust, tmp_path):
    process, questions, rows = run_locust(200, ANSWER)

    assert process.returncode == 0, process.stderr
    assert len(questions) == 100
    assert {name: int(row["Request Count"]) for name, row in rows.items()} == {
        "/ask": 100,
        "answer": 100,
        "decompose": 100,
        "retrieval": 300,
        "Aggregated": 100,  # the calls inside a request are not requests
    }
    assert float(rows["answer"]["Average Response Time"]) == pytest.approx(6000)
    assert float(rows["retrieval"]["Average Response Time"]) == pytest.approx(200)
    assert (tmp_path / "report.html").stat().st_size > 0


def test_failed_requests_are_counted_and_fail_the_run(run_locust):
    process, _, rows = run_locust(503, {"detail": "Ollama is unreachable"})

    assert process.returncode == 1
    assert rows["/ask"]["Failure Count"] == "100"
    assert set(rows) == {"/ask", "Aggregated"}
