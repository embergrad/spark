"""Offline dashboard tests, no browser or GPU needed."""

import json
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


class BaselineTests(unittest.TestCase):
    """Suggested baselines run the same workload on another framework, mode or build."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.day = 0

    def write(self, name, framework, build="a", lr=0.01, status="completed"):
        # Version 1 headers name the framework and mode as separate strings.
        self.day += 1
        stamp = f"2026-12-{self.day:02d}T12:00:00Z"
        config = {"model": "resnet", "batch_size": 64, "image_size": 128, "optimizer": "adam",
                  "lr": lr, "precision": "fp32", "trainer_sha256": build}
        events = [
            {"kind": "run", "timestamp": stamp, "framework": framework[0], "mode": framework[1], "seed": 0, "dataset": "oi20", "epochs": 1, "config": config},
            {"kind": "metric", "timestamp": stamp, "epoch": 1, "split": "train", "loss": 1.0, "samples": 100, "elapsed_s": 1.0},
            {"kind": "metric", "timestamp": stamp, "epoch": 1, "split": "val", "loss": 1.0, "accuracy": 0.5},
            {"kind": "end", "timestamp": stamp, "status": status, "elapsed_s": 2.0},
        ]
        run = self.root / name
        run.mkdir()
        (run / "metrics.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))

    def suggested(self):
        entries = {e["id"]: e for e in history(self.root, scan(self.root))}
        return {k: [b["id"] for b in e.get("_baselines", [])] for k, e in entries.items()}, entries

    def test_prefers_framework_then_mode_then_build(self):
        ember = ("ember", "graph")
        self.write("ember", ember)
        self.write("ember-repeat", ember)
        self.write("ember-build", ember, build="b")
        self.write("ember-eager", ("ember", "eager"))
        self.write("torch-old", ("torch", "eager"))
        self.write("torch-new", ("torch", "compiled"))
        self.write("torch-failed", ("torch", "eager"), status="failed")
        self.write("torch-other-lr", ("torch", "eager"), lr=0.1)
        found, entries = self.suggested()
        # Another framework first, newest first; then another mode; then another build.
        # Repeats of the same build, failed runs and other settings never match.
        self.assertEqual(found["ember"], ["torch-new", "torch-old", "ember-eager", "ember-build"])
        self.assertEqual(entries["ember"]["baseline"]["id"], "torch-new")
        self.assertIn("instead of ember graph", entries["ember"]["baseline"]["reason"])
        self.assertIn("different trainer", dict(zip(found["ember"], (b["reason"] for b in entries["ember"]["_baselines"])))["ember-build"])

    def test_no_match_means_no_baseline(self):
        self.write("ember", ("ember", "graph"))
        self.write("ember-repeat", ("ember", "graph"))
        self.write("torch-other-lr", ("torch", "eager"), lr=0.1)
        _, entries = self.suggested()
        self.assertNotIn("baseline", entries["ember"])
        self.assertNotIn("baseline", entries["torch-other-lr"])
