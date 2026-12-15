"""Measure the same Spark-enabled executable with an idle collector as baseline."""
from datetime import datetime
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "overhead"
TRACE = OUT / "current.jsonl"
EXE = ROOT / "build" / "workload"
PAIRS = 10


def run(mode, count):
    env = dict(os.environ, SPARK_TRACE=str(TRACE))
    env.pop("SPARK_NAMES", None)
    if mode == "trace" and TRACE.exists():
        TRACE.unlink()
    monitor = None
    if mode == "monitor":
        setup = time.monotonic_ns()
        monitor = subprocess.Popen(
            [sys.executable, ROOT / "telemetry/sample.py", "--interval", "0.25", "--count", "0"],
            stdout=subprocess.PIPE, text=True,
        )
    try:
        if monitor:
            first = json.loads(monitor.stdout.readline())
            ready = time.monotonic_ns()
        offset = time.time_ns() - time.monotonic_ns()
        result = subprocess.check_output(
            [EXE, "trace" if mode == "trace" else "control", str(count)],
            env=env, text=True, timeout=30,
        )
        drift = abs(time.time_ns() - time.monotonic_ns() - offset)
    finally:
        if monitor:
            stop = time.monotonic_ns()
            monitor.terminate()
            lines, _ = monitor.communicate(timeout=10)
            done = time.monotonic_ns()
    tokens = result.split()[1:]
    row = dict(zip(tokens[::2], map(int, tokens[1::2])))
    if monitor:
        if drift > 1_000_000:
            raise RuntimeError("Wall clock moved relative to monotonic time")
        times = []
        for line in lines.splitlines():
            sample = json.loads(line)
            t = round(datetime.fromisoformat(sample["timestamp"]).timestamp() * 1e9) - offset
            if sample["index"] == first["index"] and row["start"] < t < row["end"]:
                times.append(t - row["start"])
        if len(times) < 5:
            raise RuntimeError(f"Too few in-window samples: {times}")
        row.update(setup_ns=ready - setup, stop_ns=done - stop, sample_offsets_ns=times)
    if mode == "trace":
        subprocess.run(
            [sys.executable, ROOT / "native/validate.py", TRACE,
             "--ember-iterations", str(count), "--steps", str(count)],
            check=True, stdout=subprocess.DEVNULL,
        )
        row["trace_bytes"] = TRACE.stat().st_size
    return row


def summarize(mode, session=False):
    rows = [json.loads(line) for line in (OUT / f"{mode}.jsonl").read_text().splitlines()]
    if len(rows) != PAIRS:
        raise RuntimeError(f"Incomplete {mode} run")
    median = statistics.median
    rng = random.Random(42)
    ratios = [r["overhead_pct"] for r in rows]
    if session:
        def duration(row):
            return row["elapsed_ns"] + row["setup_ns"] + row["stop_ns"]

        ratios = [100 * (duration(r[mode]) / duration(r["control"]) - 1) for r in rows]
    draws = [median(rng.choices(ratios, k=PAIRS)) for _ in range(10000)]
    quantiles = statistics.quantiles(draws, n=1000, method="inclusive")
    print(json.dumps({
        "mode": mode + "_session" if session else mode,
        "median_pct": median(ratios),
        "range_pct": [min(ratios), max(ratios)],
        "bootstrap_95_pct": [quantiles[24], quantiles[974]],
        "median_setup_ns": median(r[mode]["setup_ns"] for r in rows),
        "median_stop_ns": median(r[mode]["stop_ns"] for r in rows),
    }))


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    for mode, count in (("monitor", 34000), ("trace", 5500)):
        if "--summary" in sys.argv:
            summarize(mode)
            if mode == "trace":
                summarize(mode, session=True)
            continue
        run("control", count)
        with (OUT / f"{mode}.jsonl").open("w") as log:
            for i in range(PAIRS):
                order = [mode, "control"] if i % 2 else ["control", mode]
                pair = {key: run(key, count) for key in order}
                ratio = 100 * (pair[mode]["elapsed_ns"] / pair["control"]["elapsed_ns"] - 1)
                print(json.dumps(dict(pair, overhead_pct=ratio)), file=log, flush=True)
                print(mode, i + 1, round(ratio, 3), flush=True)
        summarize(mode)
        if mode == "trace":
            summarize(mode, session=True)


if __name__ == "__main__":
    main()
