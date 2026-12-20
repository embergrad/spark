"""CPU-only trace comparison regressions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from compare_traces import (
    compare,
    contributions,
    family,
    intervals,
    match,
    read_kernels,
    step_stats,
)


class Comparison(TestCase):
    def test_nested_overlap_and_gap(self):
        events = [
            dict(start_ns=a, end_ns=b, graph_id=1, correlation_id=2, operation="op")
            for a, b in [(11, 14), (1, 5), (2, 3), (4, 7), (7, 8)]
        ]
        self.assertEqual(
            intervals(events),
            dict(
                kernel_sum_ns=12,
                kernel_union_ns=10,
                overlap_ns=2,
                span_ns=13,
                internal_gap_ns=3,
            ),
        )
        row = step_stats(events, dict(load_ns=2, call_ns=17))
        self.assertEqual(row["graph_launches"], 1)
        self.assertEqual(row["outside_span_ns"], 4)
        self.assertEqual(row["outside_union_ns"], 7)

    def test_family(self):
        self.assertEqual(
            family("_ZN17cutlass__5x_cudnn6KernelImplicitGemm"), "convolution"
        )
        self.assertEqual(
            family("_ZN5cudnn19engines_precompiled16nhwcToNchwKernel"), "NHWC to NCHW"
        )
        self.assertEqual(
            family("_ZN5cudnn19engines_precompiled16nchwToNhwcKernel"), "NCHW to NHWC"
        )
        self.assertEqual(
            family(
                "triton_poi_fused__to_copy_convolution_max_pool2d_with_indices_relu_4"
            ),
            "pooling",
        )
        self.assertEqual(family("new_gemm_like_symbol"), "unmatched")

    def test_compiler_symbol_mapping(self):
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp) / v / "trace.jsonl" for v in ("1.2.0", "1.3.0")]
            old = "ember_kernels_gpu_train__sca6A6A6A6A6A6A6A6A_e647877495309906"
            new = "ember_kernels_gpu_train__sca6A6A6A6A6A6A6A6A_0123456789abcdef"
            kernel = dict(
                kind="kernel",
                start_ns=1,
                end_ns=8,
                duration_ns=7,
                device=0,
                stream=1,
                step_id=2,
                correlation_id=8,
                graph_id=2,
                graph_node_id=42,
                external_id=3,
                operation="graph_replay",
                name=old,
            )
            summary = dict(
                kind="summary", kernels=1, correlated=1, step_kernels=1, dropped=0, failed=False
            )

            def write(path, event):
                path.write_text(json.dumps(event) + "\n" + json.dumps(summary) + "\n")

            for path in paths:
                path.parent.mkdir()
            write(paths[0], kernel)
            other = dict(
                kernel, name=new, graph_id=7, graph_node_id=56, end_ns=10, duration_ns=9
            )
            write(paths[1], other)
            a, b = compare(paths, cross_compiler=True)
            self.assertEqual(a["symbols"][old]["family"], "scale")
            self.assertEqual(b["symbols"][new]["family"], "scale")
            self.assertEqual(b["families"]["scale"]["mean_ns"], 9)

            write(paths[1], dict(other, name="unknown_symbol"))
            self.assertIn("unmatched", compare(paths)[1]["families"])
            with self.assertRaisesRegex(ValueError, "unknown_symbol"):
                compare(paths, cross_compiler=True)
            for path in paths:
                compiler = dict(
                    name="Mojo", version=path.parent.name, binary_sha256="a" * 64
                )
                header = dict(kind="run", schema=2, compiler=compiler)
                path.with_name("metrics.jsonl").write_text(json.dumps(header) + "\n")
            with self.assertRaisesRegex(ValueError, "unknown_symbol"):
                compare(paths)
            for change in (
                dict(name="memcpy32_post"),
                dict(operation="sgd"),
                dict(graph_id=0, graph_node_id=0),
            ):
                write(paths[1], dict(other, **change))
                with self.assertRaisesRegex(ValueError, "mapping differs at step 2"):
                    compare(paths)

    def test_absence_contributes_zero(self):
        counts = contributions(
            {1: [dict(duration_ns=10)], 2: [], 3: []}, lambda k: "op"
        )
        self.assertEqual(
            counts["op"], dict(calls_per_step=1 / 3, mean_ns=10 / 3, median_ns=0)
        )

    def test_mismatch(self):
        with self.assertRaisesRegex(ValueError, "order_sha256"):
            match(dict(order_sha256="a"), dict(order_sha256="b"), ["order_sha256"])

    @patch("compare_traces.read_trace")
    def test_reject_incomplete(self, read):
        k = dict(device=0, start_ns=1, end_ns=4)
        summary = dict(dropped=0, failed=False)
        read.return_value = ([k], summary)
        with self.assertRaisesRegex(ValueError, "step IDs"):
            read_kernels(Path("trace.jsonl"))
        summary["dropped"] = 1
        with self.assertRaisesRegex(ValueError, "dropped"):
            read_kernels(Path("trace.jsonl"))

    @patch(
        "compare_traces.read_steps",
        return_value={1: dict(cupti_start_ns=2, cupti_end_ns=5)},
    )
    @patch(
        "compare_traces.read_trace",
        return_value=(
            [dict(device=0, start_ns=1, end_ns=4, step_id=1)],
            dict(dropped=0, failed=False),
        ),
    )
    @patch("compare_traces.Path.exists", return_value=True)
    def test_reject_wrong_step(self, *_):
        with self.assertRaisesRegex(ValueError, "outside step"):
            compare([Path("a/trace.jsonl"), Path("b/trace.jsonl")])
