"""Synthetic CPU fixtures, independent of CUDA and Mojo."""

import json
import tempfile
import unittest
from pathlib import Path

from validate import check_steps, read_trace


class TraceTest(unittest.TestCase):
    def setUp(self):
        self.kernel = dict(
            kind="kernel",
            name="gemm",
            external_id=1,
            operation="matmul_into",
            correlation_id=3,
            device=0,
            stream=7,
            graph_id=0,
            graph_node_id=0,
            start_ns=20,
            end_ns=27,
            duration_ns=7,
        )
        self.summary = dict(
            kind="summary", kernels=1, correlated=1, dropped=0, failed=False
        )

    def read(self, *rows):
        with tempfile.TemporaryDirectory() as folder:
            trace = Path(folder) / "trace.jsonl"
            trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
            return read_trace(trace)

    def test_legacy(self):
        kernels, _ = self.read(self.kernel, self.summary)
        self.assertEqual(kernels, [self.kernel])
        with self.assertRaises(ValueError):
            check_steps(kernels, 1)

    def test_bad_timing_or_truncated_trace(self):
        with self.assertRaises(ValueError):
            self.read(self.kernel)
        with self.assertRaises(ValueError):
            self.read(dict(self.kernel, duration_ns=5), self.summary)
        with self.assertRaises(ValueError):
            self.read(self.kernel, self.summary, self.kernel)

    def test_step_preserves_unattributed_kernel(self):
        k = dict(self.kernel, step_id=1, external_id=0, operation=None)
        rows, _ = self.read(k, dict(self.summary, correlated=0, step_kernels=1))
        self.assertEqual(check_steps(rows, 1), {1: [k]})

    def test_invalid_steps(self):
        k = dict(self.kernel, step_id=1)
        with self.assertRaises(ValueError):
            self.read(k, dict(self.summary, step_kernels=0))
        with self.assertRaises(ValueError):
            self.read(dict(k, step_id=True), dict(self.summary, step_kernels=1))
        with self.assertRaises(ValueError):
            check_steps([k, dict(k, step_id=3)], 2)

    def test_window_keeps_global_ids(self):
        rows = [dict(self.kernel, step_id=i) for i in (2, 3)]
        self.assertEqual(list(check_steps(rows, 2, first=2)), [2, 3])
        for first in (0, 1, 3):
            with self.assertRaises(ValueError):
                check_steps(rows, 2, first=first)

    def test_graph_launch_cannot_cross_steps(self):
        k = dict(self.kernel, graph_id=2, graph_node_id=4, step_id=1)
        summary = dict(self.summary, kernels=2, correlated=2, step_kernels=2)
        with self.assertRaises(ValueError):
            self.read(k, dict(k, graph_node_id=5, step_id=2), summary)
