"""Offline dashboard tests, no browser or GPU needed."""

import tempfile
import unittest
from pathlib import Path

from serve import history, records, scan


class DashboardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "one"
        self.run.mkdir()

    def test_grouped_runs(self):
        group = self.run / "nested"
        group.mkdir()
        (group / "diagnostics.jsonl").touch()
        hidden = self.run / ".hidden"
        hidden.mkdir()
        (hidden / "metrics.jsonl").touch()
        (self.run / "alias").symlink_to(group, target_is_directory=True)
        other = self.run / "empty" / "third"
        other.mkdir(parents=True)
        (other / "metrics.jsonl").touch()
        self.assertEqual(list(scan(self.root)), ["one/nested"])
        self.assertEqual(list(scan(self.root)["one/nested"]), ["diagnostics.jsonl"])

    def test_partial_and_malformed(self):
        p = self.run / "metrics.jsonl"
        p.write_text('{"kind":"run"}\n{"bad":NaN}\n{"kind":')
        data = records(p)
        self.assertEqual(data, {"events": [{"kind": "run"}], "skipped": 1})
        previous = scan(self.root)
        self.assertIsNone(history(self.root, previous)[0]["end_status"])
        with p.open("a") as f:
            f.write('"end","status":1}\n')
        updated = scan(self.root)
        self.assertNotEqual(updated, previous)
        self.assertEqual(records(p)["events"][-1], {"kind": "end", "status": 1})
        self.assertEqual(history(self.root, updated)[0]["end_status"], 1)

    def test_excludes_checkpoints_and_links(self):
        (self.run / "last.npz").touch()
        (self.run / "trace.jsonl").symlink_to(self.run / "last.npz")
        (self.root / "alias").symlink_to(self.run, target_is_directory=True)
        self.assertEqual(scan(self.root), {})
        (self.run / "gpu.jsonl").touch()
        self.assertEqual(list(scan(self.root)), ["one"])
        self.assertEqual(list(scan(self.root)["one"]), ["gpu.jsonl"])
