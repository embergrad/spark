"""Compare synchronized, single-GPU kernel and memcpy coverage in two Spark runs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from compare_traces import compare, intervals, read_steps, summarize
from validate import read_trace

DIRECTIONS = ("H2D", "D2H", "D2D", "other")


def read_copies(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{path}: invalid sidecar")
    summary = rows.pop()
    if (
        summary["kind"] != "summary"
        or summary["dropped"] != 0
        or summary["failed"] is not False
        or summary["copies"] != len(rows)
        or summary["step_copies"] != sum(bool(r["step_id"]) for r in rows)
    ):
        raise ValueError(f"{path}: incomplete or inconsistent sidecar")
    for row in rows:
        if (
            row["kind"] != "memcpy"
            or not isinstance(row["direction"], str)
            or not row["direction"]
            or any(
                type(row[k]) is not int or row[k] < 0
                for k in (
                    "bytes",
                    "step_id",
                    "device",
                    "start_ns",
                    "end_ns",
                    "duration_ns",
                )
            )
            or not row["start_ns"]
            or row["duration_ns"] <= 0
            or row["end_ns"] - row["start_ns"] != row["duration_ns"]
        ):
            raise ValueError(f"{path}: invalid memcpy")
    return rows


def assign(copies, windows, device):
    # Only for a single synchronized batch in flight. Preserve raw zero IDs.
    bounds = sorted(
        (w["cupti_start_ns"], w["cupti_end_ns"], i) for i, w in windows.items()
    )
    if any(
        a >= b or (j and bounds[j - 1][1] > a) for j, (a, b, _) in enumerate(bounds)
    ):
        raise ValueError("Invalid or overlapping step windows")
    groups = defaultdict(list)
    for c in copies:
        match = [i for a, b, i in bounds if a <= c["start_ns"] < c["end_ns"] <= b]
        if (
            len(match) != 1
            or c["step_id"] not in (0, match[0])
            or c["device"] != device
        ):
            raise ValueError("Copy outside its unique step or on wrong device")
        groups[match[0]].append(c)
    return groups


def union(events):
    return intervals(events)["kernel_union_ns"] if events else 0


def stats(kernels, copies, call_ns):
    both = intervals(kernels + copies)
    busy = both["kernel_union_ns"]
    gpu = union(kernels)
    dma = union(copies)
    row = dict(
        kernels_ns=gpu,
        copies_ns=dma,
        copy_copy_overlap_ns=sum(c["duration_ns"] for c in copies) - dma,
        kernel_copy_overlap_ns=gpu + dma - busy,
        covered_ns=busy,
        span_ns=both["span_ns"],
        internal_gap_ns=both["internal_gap_ns"],
        outside_span_ns=call_ns - both["span_ns"],
        call_ns=call_ns,
        inferred=sum(not c["step_id"] for c in copies),
    )
    for d in DIRECTIONS:
        events = [
            c
            for c in copies
            if (c["direction"] if c["direction"] in DIRECTIONS else "other") == d
        ]
        row[d + "_count"] = len(events)
        row[d + "_bytes"] = sum(c["bytes"] for c in events)
        row[d + "_sum_ns"] = sum(c["duration_ns"] for c in events)
        row[d + "_union_ns"] = union(events)
        row[d + "_kernel_overlap_ns"] = gpu + union(events) - union(kernels + events)
    return row


def report(folder):
    windows = read_steps(folder)
    kernels, _ = read_trace(folder / "trace.jsonl")
    copies = assign(read_copies(folder / "memcpy.jsonl"), windows, kernels[0]["device"])
    groups = defaultdict(list)
    for k in kernels:
        groups[k["step_id"]].append(k)
    steps = {i: stats(groups[i], copies[i], w["call_ns"]) for i, w in windows.items()}
    return dict(
        path=str(folder), steps=steps, statistics=summarize(list(steps.values()))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=2)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        # Validate kernels, sample order and paired configuration first.
        compare([d / "trace.jsonl" for d in args.runs])
        results = [report(d) for d in args.runs]
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
        return
    a, b = results
    print("A", a["path"])
    print("B", b["path"])
    print(
        len(a["steps"]),
        "matched steps. Times in µs. Inferred = copies assigned by time alone.",
    )
    print(
        f"{'Per step':<26} {'A mean':>13} {'B mean':>13} {'A median':>13} {'B median':>13}"
    )
    for key, x in a["statistics"].items():
        y = b["statistics"][key]
        scale = 1000 if key.endswith("_ns") else 1
        print(
            f"{key.removesuffix('_ns'):<26} {x['mean'] / scale:13.3f} {y['mean'] / scale:13.3f} {x['median'] / scale:13.3f} {y['median'] / scale:13.3f}"
        )


if __name__ == "__main__":
    main()
