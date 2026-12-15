"""Summarize individual GPU kernel durations by operation."""

import argparse
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import median

from validate import read_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    try:
        kernels, summary = read_trace(args.trace)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    groups = defaultdict(list)
    for k in kernels:
        key = (k["operation"] or "(unknown)", k["graph_id"], k["graph_node_id"])
        groups[key].append(k["duration_ns"])
    print(
        f"{'operation':<22} {'graph':>6} {'node':>14} {'kernels':>8} {'median µs':>12} {'p95 µs':>12} {'sum ms':>12}"
    )
    for (name, graph, node), times in sorted(groups.items()):
        times.sort()
        p95 = times[ceil(0.95 * len(times)) - 1]
        print(
            f"{name:<22} {graph or '-':>6} {node or '-':>14} {len(times):8d} {median(times) / 1000:12.3f} {p95 / 1000:12.3f} {sum(times) / 1e6:12.3f}"
        )
    print(
        "Sums count overlapping GPU kernels separately and exclude gaps. Wall time can differ."
    )
    print(
        f"Correlated {summary['correlated']}/{len(kernels)}, dropped {summary['dropped']}, failed {summary['failed']}"
    )
    if not kernels or summary["dropped"] or summary["failed"]:
        raise SystemExit("WARNING: trace incomplete or empty")


if __name__ == "__main__":
    main()
