"""Only compare equivalent, completed steady-state windows."""

from collections import defaultdict
from statistics import median


def windows(points):
    result = {}
    for point in points:
        if point["phase"] != "steady":
            continue
        field = "elapsed_ns" if "elapsed_ns" in point else "call_ns"
        identity = (
            point["case"],
            field,
            point["step"],
            point["repetition"],
            point.get("iterations"),
            point.get("pair"),
        )
        if field not in point or identity in result:
            return {}
        result[identity] = point[field]
    return result


def workload(config):
    return {
        k: v
        for k, v in config.items()
        if k not in ("traced", "trace_window", "sampling_interval_s", "position")
    }


def compare(target, control):
    run, points = target
    other, timings = control
    if any(
        p["phase"] == "steady" and "device_sum_ns" in p and "elapsed_ns" not in p and "call_ns" not in p
        for p in points
    ):
        return {"excluded": "GPU kernel sums cannot be compared with wall time"}
    for field in ("framework", "compiler", "repos", "binary_sha256", "hardware", "seed", "dataset"):
        if run.get(field) != other.get(field):
            return {"excluded": f"Different {field}"}
    if workload(run["config"]) != workload(other["config"]):
        return {"excluded": "Different workload configuration"}
    if (
        not run["framework"]["version"]
        or run["seed"] is None
        or any(not repo["commit"] or repo["dirty"] is not False for repo in run["repos"].values())
        or run["compiler"]
        and not run["compiler"]["verified"]
        or run["dataset"]
        and not run["dataset"]["manifest_sha256"]
        or not run["hardware"]["os"]
        or any(not g["uuid"] for g in run["hardware"]["gpus"])
    ):
        return {"excluded": "Incomplete or unverified provenance"}
    if run["config"].get("warmup") is None or not run["config"].get("synchronization"):
        return {"excluded": "Missing warmup or synchronization"}
    measured, baseline = windows(points), windows(timings)
    if not measured or measured.keys() != baseline.keys():
        return {"excluded": "Missing, duplicate or unmatched steady windows"}
    groups = defaultdict(list)
    for key, duration in measured.items():
        groups[key[0], key[1], key[4]].append((duration, baseline[key]))
    return {
        "comparison": [
            {
                "case": case,
                "field": field,
                "iterations": iterations,
                "count": len(pairs),
                "target_ns": median(a for a, b in pairs),
                "control_ns": median(b for a, b in pairs),
                "overhead_pct": median(100 * (a / b - 1) for a, b in pairs),
            }
            for (case, field, iterations), pairs in groups.items()
        ]
    }
