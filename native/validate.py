"""Check Spark JSONL integrity and optionally the Ember example contract."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def read_trace(path):
    kernels = []
    summary = None
    with path.open() as f:
        for i, line in enumerate(f, 1):
            event = json.loads(line)
            if summary is not None or not isinstance(event, dict):
                raise ValueError(f"unexpected record on line {i}")
            if event.get("kind") == "summary":
                summary = event
                continue
            if event.get("kind") != "kernel":
                raise ValueError(f"unknown kind on line {i}")
            for key in (
                "start_ns",
                "end_ns",
                "duration_ns",
                "external_id",
                "correlation_id",
                "device",
                "stream",
                "graph_id",
                "graph_node_id",
            ):
                if type(event.get(key)) is not int or event[key] < 0:
                    raise ValueError(f"invalid {key} on line {i}")
            if not isinstance(event.get("name"), str) or not event["name"]:
                raise ValueError(f"missing kernel name on line {i}")
            if not isinstance(event["operation"], (str, type(None))):
                raise ValueError(f"invalid operation on line {i}")
            if (
                not event["duration_ns"]
                or not event["start_ns"]
                or event["end_ns"] - event["start_ns"] != event["duration_ns"]
            ):
                raise ValueError(f"invalid timing on line {i}")
            kernels.append(event)
    if summary is None:
        raise ValueError("missing final summary")
    for key in ("kernels", "correlated", "dropped"):
        if type(summary.get(key)) is not int or summary[key] < 0:
            raise ValueError(f"invalid {key} count")
    if type(summary.get("failed")) is not bool:
        raise ValueError("invalid failure flag")
    if summary["kernels"] != len(kernels) or summary["correlated"] != sum(
        k["external_id"] != 0 for k in kernels
    ):
        raise ValueError("summary counts disagree with kernel records")
    return kernels, summary


def check_ember(kernels, count):
    expected = {
        (1, "matmul_into"): count,
        (2, "relu_"): count,
        (3, "graph_replay"): 2 * count,
    }
    if Counter((k["external_id"], k["operation"]) for k in kernels) != expected:
        raise ValueError("unexpected operation counts or labels")
    graphs = defaultdict(set)
    eager = set()
    for k in kernels:
        if k["external_id"] == 3:
            if not k["graph_id"] or not k["graph_node_id"]:
                raise ValueError("missing graph or node ID")
            graphs[k["correlation_id"]].add(k["graph_node_id"])
        else:
            if k["graph_id"] or k["graph_node_id"]:
                raise ValueError("graph node attributed to eager launch")
            eager.add(k["correlation_id"])
    if (
        len(graphs) != count
        or any(len(nodes) != 2 for nodes in graphs.values())
        or len(eager) != 2 * count
        or not eager.isdisjoint(graphs)
    ):
        raise ValueError(
            "expected two eager launches and a two-node graph per iteration"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--ember-iterations", type=int)
    args = parser.parse_args()
    try:
        kernels, summary = read_trace(args.trace)
        if not kernels or summary["dropped"] or summary["failed"]:
            raise ValueError(f"empty or incomplete trace {summary}")
        if args.ember_iterations is not None:
            check_ember(kernels, args.ember_iterations)
        print(
            f"Validated {len(kernels)} kernels, {summary['correlated']} correlated, 0 dropped"
        )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
