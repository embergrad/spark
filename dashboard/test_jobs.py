"""Exercise the CLI and dashboard against disposable records, never a live queue."""

import json
import os
import subprocess
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import urlopen

from serve import Handler

SPARK = Path(__file__).resolve().parents[1] / "spark"


class JobTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = Path(tmp.name)
        (self.state / "queue").mkdir()
        (self.state / "dispatcher.lock").touch()
        self.env = dict(os.environ, EMBER_QUEUE_STATE=str(self.state))

    def write(self, key, state="queued", **fields):
        path = self.state / "queue" / (key + ".json")
        job = dict(id=key, state=state, release="alpha", command="private", env={"KEY": "private"})
        job.update(fields)
        path.write_text(json.dumps(job))
        return path

    def test_ready_order_and_prerequisites_are_read_only(self):
        self.write("j0001", "running")
        self.write("j0002", release="stable")
        self.write("j0003", after=["j0001"])
        self.write("j0004", "failed")
        blocked = self.write("j0005", after=["j0004", "j9999"])
        self.write("j0006", "passed")
        self.write("j0007", after=["j0006"])
        self.write("j0008")
        raw = subprocess.check_output([SPARK, "jobs", "--json"], env=self.env)
        self.assertNotIn(b"private", raw)
        data = json.loads(raw)
        self.assertEqual(data["dispatcher"], "stopped")
        rows = data["jobs"]
        self.assertEqual([(j["id"], j["position"]) for j in rows[:6]], [
            ("j0001", None), ("j0007", 1), ("j0008", 2), ("j0002", 3),
            ("j0003", None), ("j0005", None)])
        self.assertIn("j0001", rows[4]["reason"])
        self.assertIn("failed", rows[5]["reason"])
        self.assertIn("missing", rows[5]["reason"])
        self.assertEqual(json.loads(blocked.read_text())["state"], "queued")

    def test_job_runs_are_scoped_and_deferred_during_timing(self):
        self.write("j0001", "passed", env={"SPARK_JOB_RUNS": "api/runs"})
        self.write("j0002", "passed", env={"SPARK_JOB_RUNS": "../elsewhere"})
        out = self.state / "results/j0001/out/api"
        for name in ("accepted", "rejected"):
            run = out / "runs/release" / name
            run.mkdir(parents=True)
            (run / "metrics.jsonl").write_text('{"kind":"run"}\n')
        (out / "report.json").write_text('{"verdict":"UNVERIFIED"}')
        (out / "runs/escape").symlink_to(self.state)
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        server.runs = self.state / "unrelated"
        server.queue_state = self.state
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)

        def get(path):
            with urlopen(f"http://127.0.0.1:{server.server_port}/api/" + path, timeout=5) as response:
                return json.load(response)

        job = get("jobs?id=j0001")["jobs"][0]
        self.assertEqual((job["state"], job["verdict"]), ("passed", "UNVERIFIED"))
        self.assertEqual(job["runs"], ["release/accepted", "release/rejected"])
        self.assertEqual(get("runs"), [])
        self.assertCountEqual([r["id"] for r in get("runs?job=j0001")], job["runs"])
        for path in ("runs?job=j0002", "jobs?id=../bad", "file?job=j0001&run=release/accepted&file=log.txt"):
            with self.assertRaises(HTTPError) as exc:
                get(path)
            self.assertEqual(exc.exception.code, 404)
        (self.state / "build.paused").touch()
        with patch.dict(os.environ, EMBER_QUEUE_JOB=""):
            with self.assertRaises(HTTPError) as exc:
                get("runs")
            self.assertEqual(exc.exception.code, 423)
            self.assertEqual(get("jobs?id=j0001")["jobs"][0]["runs"], [])
        with patch.dict(os.environ, EMBER_QUEUE_JOB="j0003"):
            self.assertEqual(get("runs"), [])  # Runner's private dashboard.
