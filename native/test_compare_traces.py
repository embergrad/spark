"""CPU-only trace comparison regressions."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from compare_traces import analyze, contributions, family, intervals, match, step_stats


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
            analyze(Path("trace.jsonl"))
        summary["dropped"] = 1
        with self.assertRaisesRegex(ValueError, "dropped"):
            analyze(Path("trace.jsonl"))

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
            analyze(Path("trace.jsonl"))
