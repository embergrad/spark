"""Compare short, synchronized single-GPU training traces with explicit step IDs."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean, median
from validate import read_trace


def family(name):
    """Classify observed symbols by implementation, never infer from launch order."""
    for prefix, label in (
        ("ember_kernels_gpu_conv", "convolution"),
        ("ember_kernels_gpu_tensor_core", "GEMM / tensor core"),
        ("ember_kernels_gpu_gemm", "GEMM / tensor core"),
        ("ember_kernels_gpu_pool", "pooling"),
        ("ember_kernels_gpu_reduce", "reduction"),
        ("ember_kernels_gpu_elementwise", "elementwise"),
        ("ember_kernels_gpu_train__axp", "AXPY"),
        ("ember_kernels_gpu_train__add", "row add"),
        ("ember_kernels_gpu_train__cro", "cross entropy"),
        ("ember_kernels_gpu_train__sca", "scale"),
        ("memcpy32_post", "copy"),
    ):
        if name.startswith(prefix):
            return label
    # cuDNN uses GEMM and split-K symbols internally. Route them before BLAS.
    if "nchwToNhwcKernel" in name:
        return "NCHW to NHWC"
    if "nhwcToNchwKernel" in name:
        return "NHWC to NCHW"
    if name.startswith(
        ("_Z23implicit_convolve_sgemm", "_ZN17cutlass__5x_cudnn", "sm80_xmma_")
    ) and ("cudnn" in name or "implicit_convolve" in name):
        return "convolution"
    if name.startswith(("_ZN7cutlass7Kernel2", "_ZN8cublasLt19splitKreduce_kernel")):
        return "GEMM / tensor core"
    if name.startswith("triton_"):
        if "max_pool2d" in name:
            return "pooling"
        if "log_softmax" in name:
            return "cross entropy"
        if "convolution" in name:
            return "fused conv helpers"
        if "_to_copy_" in name and "sum" not in name:
            return "copy / cast"
        if "sum_" in name:
            return "reduction"
        if "relu" in name:
            return "elementwise"
    if "nhwcAddPaddingKernel" in name:
        return "NHWC padding"
    if "direct_copy_kernel_cuda" in name:
        return "direct copy"
    if "converting_copy_kernel_cuda" in name:
        return "copy / cast"
    if "multi_tensor_apply_kernel" in name:
        return "multi-tensor update"
    if name.startswith("memset") or "FillFunctor" in name:
        return "fill"
    return "unmatched"


def intervals(events):
    ordered = sorted((k["start_ns"], k["end_ns"]) for k in events)
    start = frontier = ordered[0][0]
    busy = total = 0
    for a, b in ordered:
        total += b - a
        busy += max(0, b - max(a, frontier))
        frontier = max(frontier, b)
    span = frontier - start
    return dict(
        kernel_sum_ns=total,
        kernel_union_ns=busy,
        overlap_ns=total - busy,
        span_ns=span,
        internal_gap_ns=span - busy,
    )


def step_stats(events, wall=None):
    stats = intervals(events)
    if wall is not None:
        stats.update(
            load_ns=wall["load_ns"],
            call_ns=wall["call_ns"],
            outside_span_ns=wall["call_ns"] - stats["span_ns"],
            outside_union_ns=wall["call_ns"] - stats["kernel_union_ns"],
        )
    graphs = [k for k in events if k["graph_id"]]
    stats.update(
        kernels=len(events),
        graph_kernels=len(graphs),
        direct_kernels=len(events) - len(graphs),
        graph_launches=len({(k["graph_id"], k["correlation_id"]) for k in graphs}),
        unnamed_operations=sum(not k["operation"] for k in events),
    )
    return stats


def read_steps(directory):
    rows = [
        json.loads(line)
        for line in (directory / "steps.jsonl").read_text().splitlines()
    ]
    steps = {r["step"]: r for r in rows}
    if (
        not rows
        or len(steps) != len(rows)
        or any(r["call_ns"] <= 0 or r["load_ns"] < 0 for r in rows)
    ):
        raise ValueError(f"{directory}: invalid step data")
    return steps


def summarize(rows):
    return {
        key: {
            "mean": mean(r[key] for r in rows),
            "median": median(r[key] for r in rows),
        }
        for key in rows[0]
    }


def contributions(steps, key):
    # Families absent from a step contribute zero in both statistics.
    per_step = defaultdict(lambda: defaultdict(int))
    counts = defaultdict(int)
    for step, events in steps.items():
        for event in events:
            label = key(event)
            counts[label] += 1
            per_step[label][step] += event["duration_ns"]
    return {
        name: dict(
            calls_per_step=counts[name] / len(steps),
            mean_ns=sum(totals.values()) / len(steps),
            median_ns=median(totals.get(i, 0) for i in steps),
        )
        for name, totals in per_step.items()
    }


def read_kernels(path):
    events, summary = read_trace(path)
    if not events or summary["dropped"] or summary["failed"]:
        raise ValueError(f"{path}: empty, failed or dropped trace")
    if len({k["device"] for k in events}) != 1:
        raise ValueError(f"{path}: expected one GPU")
    steps = defaultdict(list)
    for event in events:
        steps[event.get("step_id", 0)].append(event)
    if 0 in steps or max(steps) - min(steps) + 1 != len(steps):
        raise ValueError(f"{path}: expected consecutive positive step IDs")
    return steps


def compiler_identity(path):
    metrics = path.parent / "metrics.jsonl"
    if not metrics.is_file():
        return None
    with metrics.open() as stream:
        header = json.loads(stream.readline() or "{}")
    if isinstance(header, dict) and header.get("schema") == 2 and header.get("compiler"):
        compiler = header["compiler"]
        return compiler["name"], compiler["version"], compiler["binary_sha256"]


def check_mapping(a, b):
    # Graph and dynamic registration IDs are local to a process. Compare
    # families within a scope, never individual kernels by launch position.
    def counts(events):
        result = Counter()
        for k in events:
            label = family(k["name"])
            if label == "unmatched":
                raise ValueError(f"Unmapped compiler symbol: {k['name']}")
            scope = k["operation"] or k["external_id"]
            result[scope, bool(k["graph_id"]), label] += 1
        return result

    for step in a:
        left, right = counts(a[step]), counts(b[step])
        if left != right:
            raise ValueError(
                f"Kernel mapping differs at step {step}: "
                f"A only {left - right}, B only {right - left}"
            )


def analyze(path, steps):
    wall = read_steps(path.parent) if (path.parent / "steps.jsonl").exists() else None
    if wall is not None and steps.keys() != wall.keys():
        raise ValueError(f"{path}: timing and trace steps differ")
    if wall and any(
        "cupti_start_ns" in row or "cupti_end_ns" in row for row in wall.values()
    ):
        for i, kernels in steps.items():
            row = wall[i]
            if any(
                not (
                    row["cupti_start_ns"]
                    <= k["start_ns"]
                    < k["end_ns"]
                    <= row["cupti_end_ns"]
                )
                for k in kernels
            ):
                raise ValueError(f"{path}: kernel outside step {i} CUPTI window")
    per_step = {
        i: step_stats(steps[i], wall[i] if wall else None) for i in sorted(steps)
    }
    return dict(
        steps=per_step,
        statistics=summarize(list(per_step.values())),
        families=contributions(steps, lambda k: family(k["name"])),
        graphs=contributions(
            steps, lambda k: str(k["graph_id"]) if k["graph_id"] else "direct"
        ),
        symbols=contributions(steps, lambda k: k["name"]),
    )


MATCH = (
    "seed",
    "epoch",
    "batch_size",
    "lr",
    "image_size",
    "precision",
    "manifest_sha256",
    "initial_sha256",
    "warmup",
    "prefix_sha256",
)


def match(a, b, fields):
    for field in fields:
        if field not in a or a[field] != b.get(field):
            raise ValueError(f"Different or absent {field}")


def config(folder):
    return json.loads((folder / "config.json").read_text())


def controls(result, traced, folder):
    control = config(folder)
    match(
        traced,
        control,
        (
            *MATCH,
            "mode",
            "backend",
            "version",
            "warm_sha256",
            "predictions_first32_sha256",
        ),
    )
    match(
        traced,
        control,
        [
            field
            for field in ("layout", "input_stride", "conv_stride", "host_stride")
            if field in traced or field in control
        ],
    )
    times = read_steps(folder)
    expected = range(control["warmup"] + 1, control["warmup"] + 1 + control["steps"])
    if (
        control["traced"]
        or times.keys() != set(expected)
        or not result["steps"].keys() <= times.keys()
    ):
        raise ValueError("Invalid control steps")
    for suffix, ids in (("matched", result["steps"]), ("all", times)):
        result["statistics"].update(
            summarize(
                [
                    {
                        f"control_{suffix}_{key}": times[i][key]
                        for key in ("call_ns", "load_ns")
                    }
                    for i in ids
                ]
            )
        )
    return control


def compare(paths, control_dirs=None, *, cross_compiler=False):
    kernels = [read_kernels(p) for p in paths]
    if kernels[0].keys() != kernels[1].keys():
        raise ValueError("Trace step IDs differ")
    a, b = map(compiler_identity, paths)
    strict = cross_compiler or (a is not None and b is not None and a != b)
    if strict:
        check_mapping(*kernels)
    results = [analyze(p, steps) for p, steps in zip(paths, kernels)]
    if strict:
        for result in results:
            for name, row in result["symbols"].items():
                row["family"] = family(name)
    if control_dirs or any((p.parent / "config.json").exists() for p in paths):
        configs = [config(p.parent) for p in paths]
        match(*configs, (*MATCH, "steps", "order_sha256"))
        for result, cfg in zip(results, configs):
            first = cfg["warmup"] + 1
            if not cfg["traced"] or set(result["steps"]) != set(
                range(first, first + cfg["steps"])
            ):
                raise ValueError("Trace window differs from configuration")
        if control_dirs:
            pair = [controls(*args) for args in zip(results, configs, control_dirs)]
            match(*pair, (*MATCH, "steps", "order_sha256"))
    return results


def display(results, top):
    a, b = results
    print(f"{len(a['steps'])} matched steps. Durations in µs. Delta = B minus A.")
    print(
        f"{'Metric':<24} {'A mean':>11} {'B mean':>11} {'Delta':>11} {'A median':>11} {'B median':>11}"
    )
    for key, stats in a["statistics"].items():
        if key not in b["statistics"]:
            continue
        other = b["statistics"][key]
        scale = 1000 if key.endswith("_ns") else 1
        x, y = stats["mean"] / scale, other["mean"] / scale
        print(
            f"{key.removesuffix('_ns'):<24} {x:11.2f} {y:11.2f} {y - x:11.2f} {stats['median'] / scale:11.2f} {other['median'] / scale:11.2f}"
        )
    print("Mean summed durations per step, including overlap")
    print(
        f"{'Family':<30} {'A µs':>10} {'B µs':>10} {'Delta':>10} {'A calls':>9} {'B calls':>9}"
    )

    def get(row, key, field="mean_ns"):
        return row["families"].get(key, {}).get(field, 0)

    for key in sorted(
        a["families"].keys() | b["families"].keys(),
        key=lambda k: (-abs(get(b, k) - get(a, k)), k),
    ):
        x, y = get(a, key) / 1000, get(b, key) / 1000
        print(
            f"{key:<30} {x:10.2f} {y:10.2f} {y - x:10.2f} {get(a, key, 'calls_per_step'):9.2f} {get(b, key, 'calls_per_step'):9.2f}"
        )
    for label, result in zip(("A", "B"), results):
        print(
            f"{label} calls/step by graph ID:",
            {g: v["calls_per_step"] for g, v in result["graphs"].items()},
        )
        print(f"Top {label} symbols by mean summed µs per step")
        for name, value in sorted(
            result["symbols"].items(), key=lambda pair: -pair[1]["mean_ns"]
        )[:top]:
            print(f"{value['mean_ns'] / 1000:10.2f} {family(name):<25} {name[:150]}")
    print("Gaps and residuals include unmeasured work. They do not measure CPU time.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs=2, type=Path, metavar="TRACE")
    parser.add_argument("--controls", nargs=2, type=Path, metavar="DIR")
    parser.add_argument(
        "--cross-compiler",
        action="store_true",
        help="Check kernel families per step and operation even without run headers",
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    paths = [p / "trace.jsonl" if p.is_dir() else p for p in args.traces]
    try:
        results = compare(paths, args.controls, cross_compiler=args.cross_compiler)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
    else:
        print("A", paths[0])
        print("B", paths[1])
        display(results, args.top)


if __name__ == "__main__":
    main()
