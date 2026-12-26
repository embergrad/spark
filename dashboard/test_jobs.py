"""Exercise the CLI and dashboard against disposable records, never a live queue."""

import fcntl
import json
import os
import subprocess
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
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
        self.env = dict(os.environ, HOME=str(self.state), EMBER_QUEUE_STATE=str(self.state))

    def write(self, key, state="queued", **fields):
        path = self.state / "queue" / (key + ".json")
        job = dict(id=key, state=state, release="alpha", command="private", env={"KEY": "private"})
        job.update(fields)
        path.write_text(json.dumps(job))
        return path

    def test_pc_queue_must_be_distinct_and_share_locks(self):
        pc = self.state / ".local/state/ember-pc"
        old = pc.with_name("ember")
        (old / "queue").mkdir(parents=True)
        pc.mkdir()
        (pc / "queue").symlink_to(old / "queue")
        for name in ("build.lock", "dispatcher.lock", "verify.lock"):
            (old / name).touch()
            (pc / name).symlink_to(old / name)

        def inspect(path):
            return subprocess.run([SPARK, "jobs"], env=dict(self.env, EMBER_QUEUE_STATE=str(path)),
                                  capture_output=True, text=True)

        self.assertIn("retired", inspect(old).stderr)
        self.assertIn("retired", inspect(pc).stderr)
        (pc / "queue").unlink()
        (pc / "queue").mkdir()
        self.assertEqual(inspect(pc).returncode, 0)
        (pc / "verify.lock").unlink()
        (pc / "verify.lock").touch()
        self.assertIn("unshared verify.lock", inspect(pc).stderr)

    def test_ready_order_and_prerequisites_are_read_only(self):
        self.write("j0001a", "running")
        self.write("j0002", release="stable")
        self.write("j0003", after=["j0001a"])
        self.write("j0004", "failed", reason="tree: prepare 'private' failed")
        blocked = self.write("j0005", after=["j0004", "j9999"])
        self.write("j0006_0", "passed")
        self.write("j0007", after=["j0006_0"])
        self.write("j0008")
        self.write("j0009", "failed", reason="command exited 4")
        self.write("j0010", "failed", reason="command exited 4: private")
        self.write("j0011", "blocked", reason="prerequisite not passed: j0004, j0009b")
        raw = subprocess.check_output([SPARK, "jobs", "--json"], env=self.env)
        self.assertNotIn(b"private", raw)
        self.assertIn(b"command exited 4", raw)
        self.assertIn(b"Worktree setup failed", raw)
        self.assertIn(b"prerequisite not passed: j0004, j0009b", raw)
        data = json.loads(raw)
        self.assertEqual(data["dispatcher"], "stopped")
        rows = data["jobs"]
        self.assertEqual([(j["id"], j["position"]) for j in rows[:6]], [
            ("j0001a", None), ("j0007", 1), ("j0008", 2), ("j0002", 3),
            ("j0003", None), ("j0005", None)])
        self.assertEqual(rows[4]["reason"], "Waiting for j0001a")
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

        def check_error(path, status):
            with self.assertRaises(HTTPError) as exc:
                get(path)
            with exc.exception as response:
                self.assertEqual(response.code, status)

        for path in ("runs?job=j0002", "jobs?id=../bad", "file?job=j0001&run=release/accepted&file=log.txt"):
            check_error(path, 404)
        marker = self.state / "build.paused"
        marker.touch()
        self.assertEqual(get("runs"), [])  # Stopped dispatcher, stale marker.
        (self.state / "build.lock").touch()
        for name in ("dispatcher.lock", "build.lock"):
            with (self.state / name).open() as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                check_error("runs", 423)
                paused = get("jobs?id=j0001")
                self.assertTrue(paused["timed"])
                self.assertEqual(paused["jobs"][0]["runs"], [])
        self.assertFalse(get("jobs")["timed"])
        self.assertCountEqual([r["id"] for r in get("runs?job=j0001")], job["runs"])
        self.assertTrue(marker.exists())
        server.queue_state = None  # Runner's private dashboard.
        self.assertEqual(get("runs"), [])
        check_error("jobs", 503)
        check_error("runs?job=j0001", 404)
