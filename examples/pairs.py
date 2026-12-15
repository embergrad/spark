"""Run matched pairs and report warm-loop overhead in percent."""

import json
import os
import random
import statistics
import subprocess
import sys
from pathlib import Path


def main():
    exe, iterations, pairs = sys.argv[1:]
    pairs = int(pairs)
    if pairs < 2:
        raise SystemExit("Set PAIRS to at least 2.")
    trace = Path(os.environ["SPARK_TRACE"])
    validator = Path(__file__).resolve().parents[1] / "native/validate.py"
    ratios = []
    setup, stop = [], []
    for i in range(pairs):
        output = trace.with_name(f"{trace.stem}-{i+1:02d}{trace.suffix}")
        order = ["control", "trace"] if i % 2 == 0 else ["trace", "control"]
        elapsed = {}
        for mode in order:
            log = subprocess.check_output(
                [exe, mode, iterations], text=True,
                env={**os.environ, "SPARK_TRACE": str(output)},
            )
            print(i + 1, log.strip(), flush=True)
            data = log.split()
            elapsed[mode] = int(data[data.index("elapsed_ns") + 1])
            if mode == "trace":
                setup.append(int(data[data.index("setup_ns") + 1]))
                stop.append(int(data[data.index("stop_ns") + 1]))
        subprocess.run(
            [sys.executable, validator, str(output), "--ember-iterations", iterations],
            check=True,
        )
        ratios.append(100 * (elapsed["trace"] / elapsed["control"] - 1))

    rng = random.Random(42)
    median = statistics.median
    bootstrap = [median(rng.choices(ratios, k=pairs)) for _ in range(10000)]
    ci = statistics.quantiles(bootstrap, n=1000, method="inclusive")
    print(json.dumps({
        "median_pct": median(ratios), "range_pct": [min(ratios), max(ratios)],
        "bootstrap_95_pct": [ci[24], ci[974]],
        "median_setup_ns": median(setup), "median_stop_ns": median(stop),
    }))


if __name__ == "__main__":
    main()
