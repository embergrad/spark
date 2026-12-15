"""Run one isolated Nsight Compute counter probe on the Ember control binary."""

import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

METRICS = (
    "sm__cycles_elapsed.max",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes_op_read.sum",
    "dram__bytes_op_write.sum",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_bytes.sum",
)


def finish(status, **details):
    print(json.dumps({"status": status, **details}, indent=2))
    sys.exit(0 if status == "available" else 1)


def main():
    ncu = shutil.which("ncu")
    binary = Path(__file__).resolve().parents[1] / "build" / "ember_gpu"
    if not ncu:
        finish("missing_ncu")
    if not binary.is_file():
        finish("missing_workload", path=str(binary))
    cmd = [
        ncu,
        "--kernel-name",
        "regex:.*gemm.*",
        "--launch-count",
        "1",
        "--metrics",
        ",".join(METRICS),
        "--print-units",
        "base",
        "--csv",
        "--page",
        "raw",
        str(binary),
        "control",
        "1",
    ]
    proc = subprocess.run(
        cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    lines = proc.stdout.splitlines()
    if "ERR_NVGPUCTRPERM" in proc.stdout:
        finish("permission_denied", error="ERR_NVGPUCTRPERM")
    if proc.returncode or not any(
        "control iterations 1" in line and "verified" in line for line in lines
    ):
        finish(
            "workload_or_profiler_failed",
            code=proc.returncode,
            output=proc.stdout[:1000],
        )
    offset = next((i for i, line in enumerate(lines) if line.startswith('"ID",')), None)
    if offset is None:
        finish("no_kernel", output=proc.stdout[:1000])
    rows = list(csv.reader(lines[offset : offset + 3]))
    if len(rows) != 3:
        finish("missing_counter_row")
    headers, units, data = rows
    values = dict(zip(headers, data))
    labels = dict(zip(headers, units))
    measured = {}
    for key in METRICS:
        try:
            number = float(values[key].replace(",", ""))
        except (KeyError, ValueError):
            continue
        if math.isfinite(number):
            measured[key] = {"value": number, "unit": labels[key]}
    missing = sorted(set(METRICS) - measured.keys())
    if not measured.get("sm__cycles_elapsed.max", {}).get("value", 0) > 0:
        finish("no_sm_cycles", missing=missing)
    finish(
        "partial" if missing else "available",
        kernel=values["Kernel Name"],
        gpu=values.get("device__attribute_display_name"),
        compute_capability=values.get("CC"),
        metrics=measured,
        missing=missing,
    )


if __name__ == "__main__":
    main()
