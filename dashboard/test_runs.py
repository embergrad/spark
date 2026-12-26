"""Run format, import and cross-run comparison contracts."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from import_control import import_control
from run_schema import read_run
from serve import history, records, scan

TARGET = "group/adam-700a3253-c785-493a-a141-45790266ca28"
STAMP = "2026-12-18T12:00:00Z"


def example(compiler="1.3.0"):
    run = {
        "kind": "run",
        "timestamp": STAMP,
        "schema": 2,
        "role": "candidate",
        "run_id": TARGET,
        "repos": {
            "nico-byte/spark": {"commit": "a" * 40, "dirty": False},
            "nico-byte/ember": {"commit": "b" * 40, "dirty": False},
        },
        "framework": {"name": "ember", "mode": "graph", "version": "0.5.4a1"},
        "compiler": {
            "name": "Mojo",
            "version": compiler,
            "verified": True,
            "version_output": f"Mojo {compiler}",
            "binary_sha256": hashlib.sha256(compiler.encode()).hexdigest(),
        },
        "hardware": {
            "os": "Linux WSL2",
            "driver": "621.40",
            "cuda_runtime": "13.3",
            "cuda_toolkit": "13.3",
            "gpus": [{"name": "Example GPU", "uuid": "GPU-example", "index": 0, "vram_mib": 16384}],
        },
        "seed": 0,
        "dataset": None,
        "config": {"model": "Adam", "warmup": 8, "synchronization": "before and after"},
    }
    points = [
        {
            "kind": "point",
            "timestamp": STAMP,
            "case": "adam-fp32",
            "phase": "steady",
            "pair": i,
            "position": 1,
            "step": 17,
            "iterations": 512,
            "repetition": i,
            "elapsed_ns": ns,
        }
        for i, ns in enumerate([12000, 20000, 45000], 1)
    ]
    return [
        run,
        *points,
        {
            "kind": "end",
            "status": "completed",
            "elapsed_s": 1.2,
            "timestamp": "2026-12-18T12:00:01.2+00:00",
        },
    ]


def write(path, events):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in events))


class SchemaTests(unittest.TestCase):
    def test_strict_v2(self):
        events = example()
        data = {"events": events, "skipped": 0}
        self.assertFalse(read_run(TARGET, data)["issues"])
        self.assertTrue(read_run("renamed", data)["issues"])
        self.assertFalse(read_run(TARGET, {**data, "events": events[:-1]})["issues"])
        for status in (None, "passed", "0", 0, "Completed", "unknown"):
            events[-1]["status"] = status
            self.assertIn("Invalid or missing end status", read_run(TARGET, data)["issues"])
        for field, bad in (
            ("seed", True),
            ("timestamp", "2026-12-18"),
            ("repos", {"x/y": {"commit": "abc", "dirty": False}}),
            ("compiler", {"verified": True}),
            ("hardware", {"os": "Linux"}),
            ("dataset", "example"),
            ("framework", {"name": "pytorch", "version": "2.15.0", "mode": "compiled"}),
        ):
            rows = example()
            rows[0][field] = bad
            self.assertTrue(read_run(TARGET, {**data, "events": rows})["issues"], field)
        events[0]["schema"] = 3
        self.assertTrue(read_run(TARGET, data)["unsupported"])

    def test_stock_compilers_are_different_builds_of_the_same_workload(self):
        baseline = "group/stock-96a31677-4332-457b-be03-74421022d102"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for key, version in ((baseline, "1.2.0"), (TARGET, "1.3.0")):
                header, *_, end = example(version)
                header.update(
                    run_id=key,
                    dataset={"name": "tiny", "manifest_sha256": "c" * 64, "split_counts": {"train": 8}},
                )
                metric = dict(kind="metric", timestamp=STAMP, split="train", samples=8, elapsed_s=1)
                write(root / key / "metrics.jsonl", [header, metric, end])
            entries = {e["id"]: e for e in history(root, scan(root))}
            self.assertEqual(entries[TARGET]["baseline"]["id"], baseline)
            self.assertIn("different compiler", entries[TARGET]["baseline"]["reason"])
            self.assertEqual(entries[baseline]["baseline"]["id"], TARGET)

    def test_oi20_training_runs(self):
        ember = "oi20/oi20-ember-graph-11157cc2-4174-45d0-b01e-c4fa16d5a9d8"
        torch = "oi20/oi20-torch-reduce-overhead-cl-cudnn-c3b55807-1a18-4e8f-a2a5-0565f9a86ba7"

        def events(key, framework, compiler):
            header, *_, end = example()
            header.update(
                run_id=key,
                role="experiment",
                framework=framework,
                compiler=compiler,
                config={"epochs": 30, "precision": "bf16"},
                epochs=30,
                dataset={"name": "oi20", "split_counts": {"train": 50000, "validation": 5000}},
            )
            settings = dict(kind="config", timestamp=STAMP, mode="raw", model="nf-resnet", batch_size=128)
            train = dict(kind="metric", timestamp=STAMP, split="train", epoch=1, samples=8, elapsed_s=1, loss=2.5)
            val = dict(kind="metric", timestamp=STAMP, split="validation", epoch=1, accuracy=0.8)
            return [header, settings, train, val, end]

        graph = {"name": "ember", "mode": "graph", "version": "0.5.7"}
        compiled = {"name": "pytorch", "mode": "reduce-overhead+cl+cudnn", "version": "2.15.0"}
        mojo = {"name": "mojo", "version": "1.3.0"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / ember / "metrics.jsonl", events(ember, graph, mojo))
            write(root / torch / "metrics.jsonl", events(torch, compiled, None))
            entries = {e["id"]: e for e in history(root, scan(root))}
            header = read_run(ember, records(root / ember / "metrics.jsonl"))["header"]
        for entry in entries.values():
            self.assertNotIn("issue", entry)
            self.assertEqual((entry["model"], entry["best"]["value"]), ("nf-resnet", 0.8))
        self.assertEqual(entries[ember]["baseline"]["id"], torch)
        self.assertEqual(entries[torch]["framework"], "pytorch compiled+cl+cudnn reduce-overhead")
        self.assertFalse(header["compiler"]["verified"])
        self.assertIsNone(header["compiler"]["version"])
        self.assertEqual(header["compiler"]["package_version"], "1.3.0")

        for field, bad in (
            ("framework", {**compiled, "mode": "reduce-overhead+fast"}),
            ("framework", {**compiled, "mode": "graph"}),
            ("compiler", {"version": "1.3.0"}),
            ("dataset", {"name": "oi20", "split_counts": {"train": "50000"}}),
            ("dataset", {"name": "oi20"}),
        ):
            rows = events(torch, compiled, None)
            rows[0][field] = bad
            self.assertTrue(read_run(torch, {"events": rows, "skipped": 0})["issues"], bad)
        rows = events(torch, compiled, None)
        rows[3]["accuracy"] = 80
        self.assertIn("Invalid accuracy on event 4", read_run(torch, {"events": rows, "skipped": 0})["issues"])

    def test_missing_provenance_warns_but_stays_readable(self):
        metric = dict(kind="metric", timestamp=STAMP, split="test", epoch=1, accuracy=0.9)

        def read(compiler, dataset, mode="mojo-graph", **fields):
            header, *_, end = example()
            header["framework"]["mode"] = mode
            header.update(compiler=compiler or header["compiler"], dataset=dataset)
            return read_run(TARGET, {"events": [header, {**metric, **fields}, end], "skipped": 0})

        bare = {"name": "mojo", "version": "1.3.0"}
        counts = {"name": "mnist", "split_counts": {"train": 60000, "test": 10000}}
        complete = {**counts, "manifest_sha256": "c" * 64}
        compiler, dataset = "Invalid compiler binary evidence", "Invalid dataset metadata"
        for args, issues in (
            ((None, complete), []),
            ((bare, {"name": "mnist"}), [compiler, dataset]),
            ((bare, counts), [compiler, dataset]),
            ((bare, complete), [compiler]),
        ):
            result = read(*args)
            self.assertEqual((result["issues"], result["readable"]), (issues, True))
        self.assertFalse(read(bare, complete, mode="mojo")["readable"])
        self.assertFalse(read(bare, complete, accuracy=90)["readable"])

    def test_optimizer_check_is_not_a_timed_repetition(self):
        events = example()
        os = {"name": "Ubuntu", "kernel": "6.18", "wsl": True}
        events[0]["hardware"].update(os=os, cpu="Example CPU", cuda_runtime=None)
        events[0]["config"].update(arm="repeat", workload_source={"commit": "c" * 40, "dirty": True})
        events[0].update(role="baseline", seed=None)
        check = dict(events[1], phase="check", checked_values=32, max_abs_error=0)
        for key in ("elapsed_ns", "repetition", "iterations"):
            del check[key]
        events.insert(-1, check)
        data = {"events": events, "skipped": 0}
        self.assertFalse(read_run(TARGET, data)["issues"])
        os["wsl"] = "false"
        self.assertTrue(read_run(TARGET, data)["issues"])
        os["wsl"] = False
        del events[1]["repetition"]
        self.assertIn("Invalid point identity on event 2", read_run(TARGET, data)["issues"])

    def test_legacy_precedence_and_conflicting_metrics(self):
        header = {
            "kind": "run",
            "run_id": "leaf",
            "seed": 0,
            "config": {"seed": 42, "batch": 8, "size": 64, "sdk": "1.2.0"},
        }
        metric = {"kind": "metric", "backend": "torch", "version": "2.15.0+cu132", "mode": "compile"}
        events = [header, metric]
        for schema in (None, 1):
            if schema:
                header["schema"] = schema
            result = read_run("g/leaf", {"events": events})["header"]
            self.assertEqual((result["run_id"], result["seed"]), ("g/leaf", 0))
            self.assertEqual((result["config"]["batch_size"], result["config"]["image_size"]), (8, 64))
            self.assertEqual(result["framework"]["version"], metric["version"])
            self.assertFalse(result["compiler"]["verified"])
            self.assertNotIn("batch_size", header["config"])
        events.append({**metric, "version": "2.14.0"})
        self.assertIsNone(read_run("g/leaf", {"events": events})["header"]["framework"]["version"])


class ControlTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "runs"
        self.source = Path(tmp.name) / "raw.jsonl"
        self.target = self.root / TARGET / "metrics.jsonl"
        write(self.target, example())
        self.control = example()
        self.control[0].update(traced=False)
        for point, ns in zip(self.control[1:-1], [10000, 20000, 30000], strict=True):
            point.update(position=2, elapsed_ns=ns)

    def ingest(self, target=TARGET):
        write(self.source, self.control)
        key = import_control(self.root, self.source, target)
        return next(e for e in history(self.root, scan(self.root)) if e["id"] == key)

    def test_import_is_idempotent_and_preserves_pairs(self):
        original = self.target.read_bytes()
        entry = self.ingest()
        self.assertEqual(self.ingest(), entry)
        self.assertEqual(len(scan(self.root)), 2)
        self.assertEqual(self.target.read_bytes(), original)
        result = records(self.root / entry["id"] / "metrics.jsonl")["events"]
        self.assertEqual(result[0]["source_sha256"], hashlib.sha256(self.source.read_bytes()).hexdigest())
        self.assertEqual(result[1:], self.control[1:])
        row = entry["comparison"][0]
        self.assertEqual((row["count"], row["target_ns"], row["control_ns"]), (3, 20000, 20000))
        self.assertAlmostEqual(row["overhead_pct"], 20)  # median of 20%, 0%, 50%
        self.assertIn("excluded", self.ingest("absent"))

    def test_other_compilers_are_not_overhead_controls(self):
        for version in ("1.2.0", "1.2.0+ember.5"):
            self.control[0]["compiler"] = example(version)[0]["compiler"]
            self.assertEqual(self.ingest()["excluded"], "Different compiler")

    def test_device_sums_are_not_wall_times(self):
        events = example()
        for point in events[1:-1]:
            point["device_sum_ns"] = point.pop("elapsed_ns")
        write(self.target, events)
        entry = self.ingest()
        self.assertEqual(entry["control_for"], TARGET)
        self.assertIn("GPU", entry["excluded"])
        self.assertNotIn("comparison", entry)

    def test_reject_bad_input_without_publishing(self):
        for target in ("../escape", "/absolute", "one/two/three", ".hidden", "g/.."):
            with self.assertRaises(ValueError):
                self.ingest(target)
        self.control[1]["traced"] = True
        with self.assertRaises(ValueError):
            self.ingest()
        self.control.pop()
        with self.assertRaises(ValueError):
            self.ingest()
        self.assertEqual(list(scan(self.root)), [TARGET])

    def test_excluded_controls_remain_visible(self):
        for index, field, value in [
            (0, "seed", 37),
            (1, "step", 99),
            (1, "phase", "warmup"),
            (1, "iterations", 12),
            (-1, "status", "interrupted"),
            (-1, "status", "failed"),
        ]:
            previous = self.control[index][field]
            self.control[index][field] = value
            entry = self.ingest()
            self.assertEqual(entry["control_for"], TARGET)
            self.assertIn("excluded", entry)
            self.assertNotIn("comparison", entry)
            self.control[index][field] = previous

    def test_native_steps_preserve_scope(self):
        metadata = self.source.with_name("metadata.jsonl")
        write(metadata, [self.control[0], self.control[-1]])
        write(self.source, [{"step": 49, "load_ns": 0, "call_ns": 3401}])
        key = import_control(self.root, self.source, TARGET, metadata)
        point = records(self.root / key / "metrics.jsonl")["events"][1]
        self.assertNotIn("elapsed_ns", point)
        self.assertEqual((point["load_ns"], point["call_ns"]), (0, 3401))
        self.assertEqual(point["timestamp"], self.control[-1]["timestamp"])
        self.assertEqual(point["timestamp_basis"], "window_end")

    def test_links_recheck_provenance_and_target_state(self):
        entry = self.ingest()
        target = example()
        target[0]["hardware"]["gpus"][0]["uuid"] = "GPU-other"
        write(self.target, target)
        self.assertEqual(self.ingest()["excluded"], "Different hardware")
        target = example()
        target[-1]["status"] = "failed"
        write(self.target, target)
        self.assertIn("excluded", self.ingest())
        write(self.target, example())
        (self.root / entry["id"] / "trace.jsonl").touch()
        self.assertEqual(self.ingest()["excluded"], "Trace present on control")

    def test_duplicate_source_is_not_counted_twice(self):
        first = self.ingest()
        duplicate = "copy-96a31677-4332-457b-be03-74421022d102"
        events = records(self.root / first["id"] / "metrics.jsonl")["events"]
        events[0]["run_id"] = duplicate
        write(self.root / duplicate / "metrics.jsonl", events)
        entries = history(self.root, scan(self.root))
        self.assertEqual(sum("comparison" in entry for entry in entries), 1)
        self.assertEqual(sum(entry.get("excluded") == "Duplicate source" for entry in entries), 1)
