"""Synthetic sidecar regressions without a GPU."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from compare_copies import assign, read_copies, stats


def event(a, b, step=0):
    return dict(
        kind="memcpy",
        start_ns=a,
        end_ns=b,
        duration_ns=b - a,
        device=0,
        bytes=100,
        direction="H2D",
        step_id=step,
    )


class Copies(TestCase):
    def test_overlap(self):
        row = stats([event(3, 8), event(15, 18)], [event(1, 6), event(4, 7)], 20)
        self.assertEqual(row["H2D_count"], 2)
        self.assertEqual(row["H2D_bytes"], 200)
        self.assertEqual(row["H2D_sum_ns"], 8)
        self.assertEqual(row["H2D_union_ns"], 6)
        self.assertEqual(row["copy_copy_overlap_ns"], 2)
        self.assertEqual(row["kernel_copy_overlap_ns"], 4)
        self.assertEqual(row["H2D_kernel_overlap_ns"], 4)
        self.assertEqual(row["covered_ns"], 10)
        self.assertEqual(row["internal_gap_ns"], 7)
        self.assertEqual(row["outside_span_ns"], 3)

    def test_no_copies(self):
        row = stats([event(2, 7)], [], 10)
        self.assertEqual(row["copies_ns"], 0)
        self.assertEqual(row["kernel_copy_overlap_ns"], 0)
        self.assertEqual(row["covered_ns"], 5)

    def test_inference(self):
        windows = {
            1: dict(cupti_start_ns=1, cupti_end_ns=5),
            2: dict(cupti_start_ns=5, cupti_end_ns=10),
        }
        c = event(5, 10)
        self.assertEqual(assign([c], windows, 0)[2], [c])
        self.assertEqual(c["step_id"], 0)
        for invalid in (event(4, 6), event(5, 9, 1), event(10, 12), dict(c, device=1)):
            with self.assertRaises(ValueError):
                assign([invalid], windows, 0)
        windows[2]["cupti_start_ns"] = 4
        with self.assertRaises(ValueError):
            assign([c], windows, 0)

    def test_sidecar_integrity(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "memcpy.jsonl"

            def write(c, summary):
                path.write_text(json.dumps(c) + "\n" + json.dumps(summary) + "\n")

            c = event(1, 3)
            s = dict(kind="summary", copies=1, step_copies=0, dropped=0, failed=False)
            write(c, s)
            self.assertEqual(read_copies(path), [c])
            for bad in (
                dict(s, failed=True),
                dict(s, dropped=1),
                dict(s, copies=2),
                dict(s, step_copies=1),
            ):
                write(c, bad)
                with self.assertRaises(ValueError):
                    read_copies(path)
            for bad in (
                dict(c, duration_ns=0),
                dict(c, bytes=-1),
                dict(c, kind="kernel"),
            ):
                write(bad, s)
                with self.assertRaises(ValueError):
                    read_copies(path)
