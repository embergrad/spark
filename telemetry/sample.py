"""Sample all visible NVIDIA GPUs as JSON Lines using only the standard library."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

FIELDS = {
    "index": "index",
    "name": "name",
    "uuid": "uuid",
    "pstate": "pstate",
    "temperature_c": "temperature.gpu",
    "sm_mhz": "clocks.current.sm",
    "memory_mhz": "clocks.current.memory",
    "power_w": "power.draw",
    "power_limit_w": "power.limit",
    "vram_used_mib": "memory.used",
    "vram_total_mib": "memory.total",
    "gpu_util_pct": "utilization.gpu",
    "memory_util_pct": "utilization.memory",
    "ecc_uncorrected_volatile": "ecc.errors.uncorrected.volatile.total",
}


def query(exe, fields):
    args = [exe, "--query-gpu=" + ",".join(fields.values()), "--format=csv,noheader,nounits"]
    result = subprocess.run(args, capture_output=True, text=True, timeout=10)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout).strip() or "GPU query failed")
    rows = list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
    if not rows or any(len(row) != len(fields) for row in rows):
        raise RuntimeError("Missing or malformed GPU data")
    return rows


def parse(key, value):
    value = value.strip()
    if not value or value.startswith("[") or value == "N/A":
        return None
    if key in ("name", "uuid", "pstate"):
        return value
    try:
        number = float(value)
        if math.isfinite(number):
            return int(number) if number.is_integer() else number
    except ValueError:
        pass
    return None


def sample(exe, count, interval):
    fields = FIELDS.copy()
    i = 0
    while not count or i < count:
        start = time.monotonic()
        try:
            rows = query(exe, fields)
        except RuntimeError:
            if i:
                raise
            # Older drivers reject an entire query for a single unknown field.
            query(exe, {"index": "index"})
            for key, field in list(fields.items()):
                if key != "index":
                    try:
                        query(exe, {key: field})
                    except RuntimeError:
                        del fields[key]
            rows = query(exe, fields)
        timestamp = datetime.now(timezone.utc).isoformat()
        for row in rows:
            data = dict.fromkeys(FIELDS)
            data.update((k, parse(k, v)) for k, v in zip(fields, row))
            if data["index"] is None:
                raise RuntimeError("Missing GPU index")
            print(json.dumps({"timestamp": timestamp, **data}), flush=True)
        i += 1
        if not count or i < count:
            time.sleep(max(0, interval - (time.monotonic() - start)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1, help="sample rounds, 0 streams indefinitely")
    parser.add_argument("--interval", type=float, default=1, help="seconds between rounds")
    args = parser.parse_args()
    if args.count < 0 or not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("count must be nonnegative and interval must be finite and positive")
    exe = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    if not Path(exe).is_file():
        parser.exit(1, "nvidia-smi unavailable on PATH or in WSL driver directory\n")
    try:
        sample(exe, args.count, args.interval)
    except KeyboardInterrupt:
        return
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        sys.exit(f"GPU telemetry unavailable: {exc}")


if __name__ == "__main__":
    main()
