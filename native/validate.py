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
            if type(event.get("step_id", 0)) is not int or event.get("step_id", 0) < 0:
                raise ValueError(f"invalid step ID on line {i}")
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
    if any("step_id" in k for k in kernels) or "step_kernels" in summary:
        if (
            type(summary.get("step_kernels")) is not int
            or any("step_id" not in k for k in kernels)
            or summary["step_kernels"] != sum(k["step_id"] != 0 for k in kernels)
        ):
            raise ValueError("step summary disagrees with kernel records")
        launches = {}
        for k in kernels:
            scope = (k["step_id"], k["external_id"])
            if launches.setdefault(k["correlation_id"], scope) != scope:
                raise ValueError("one launch spans multiple scopes")
    return kernels, summary


def check_steps(kernels, count, first=1):
    by_step = defaultdict(list)
    for k in kernels:
        by_step[k.get("step_id", 0)].append(k)
    last = first + count - 1
    if (
        first < 1
        or count < 1
        or len(by_step) != count
        or min(by_step) != first
        or max(by_step) != last
    ):
        raise ValueError(f"expected consecutive positive steps {first} through {last}")
    return by_step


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


def check_training(kernels, count):
    by_step = check_steps(kernels, count)
    eager = {(1, "matmul_into"), (2, "relu_"), (5, "backward"), (6, "mse"), (7, "sgd")}
    previous_nodes = None
    for step, events in by_step.items():
        labels = {(k["external_id"], k["operation"]) for k in events}
        if step % 2:
            if labels != eager:
                raise ValueError(f"unexpected eager labels at step {step}: {labels}")
            if any(k["graph_id"] or k["graph_node_id"] for k in events):
                raise ValueError(f"unexpected graph in eager step {step}")
        else:
            if labels != {(3, "graph_replay")}:
                raise ValueError(f"unexpected replay labels at step {step}")
            launches = {k["correlation_id"] for k in events}
            graphs = {k["graph_id"] for k in events}
            nodes = {k["graph_node_id"] for k in events}
            if (
                len(launches) != 1
                or len(graphs) != 1
                or 0 in graphs
                or 0 in nodes
                or len(nodes) != len(events)
                or len(nodes) < 2
            ):
                raise ValueError(f"expected a single multi-node replay at step {step}")
            if previous_nodes is not None and previous_nodes != (graphs, nodes):
                raise ValueError(f"graph nodes changed at step {step}")
            previous_nodes = graphs, nodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--ember-iterations", type=int)
    parser.add_argument(
        "--steps",
        type=int,
        help="Require every kernel to belong to one of N consecutive steps",
    )
    parser.add_argument(
        "--training-steps",
        type=int,
        help="Check alternating eager and replay steps in auto.mojo",
    )
    parser.add_argument(
        "--first-step", type=int, help="First global step for --steps (default 1)"
    )
    args = parser.parse_args()
    if args.first_step is not None and args.steps is None:
        parser.error("--first-step requires --steps")
    try:
        kernels, summary = read_trace(args.trace)
        if not kernels or summary["dropped"] or summary["failed"]:
            raise ValueError(f"empty or incomplete trace {summary}")
        if args.training_steps is not None:
            check_training(kernels, args.training_steps)
            print(f"Validated {args.training_steps} alternating training steps")
        if args.steps is not None:
            first = 1 if args.first_step is None else args.first_step
            by_step = check_steps(kernels, args.steps, first)
            if args.ember_iterations is not None:
                for step in by_step.values():
                    check_ember(step, 1)
            print(f"Validated {len(by_step)} steps")
        if args.ember_iterations is not None:
            check_ember(kernels, args.ember_iterations)
        print(
            f"Validated {len(kernels)} kernels, {summary['correlated']} correlated, 0 dropped"
        )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
