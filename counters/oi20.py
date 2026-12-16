"""Profile exact OI-20 RGB convolution symbols with stock Ember in eager mode."""

import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

SYMBOLS = {
    "rgb_forward": "ember_kernels_gpu_gemm__gemm6A6A6A6A6A6A6A6A_7f237042bb15a6ae",
    "stage2_forward": "ember_kernels_gpu_conv_tensor6A6A6A6A6A6A_5cea290c0d8c5703",
    "stage3_forward": "ember_kernels_gpu_conv_tensor6A6A6A6A6A6A_9f348cdd05cc255c",
    "stage2_wgrad": "ember_kernels_gpu_conv_tensor6A6A6A6A6A6A_4248b650ef9306e6",
    "rgb_wgrad": "ember_kernels_gpu_conv__weig6A6A6A6A6A6A6A6A_1207d02f18aeda43",
}

METRICS = (
    "launch__registers_per_thread",
    "launch__block_size",
    "launch__grid_size",
    "launch__shared_mem_per_block_allocated",
    "launch__occupancy_limit_registers",
    "launch__occupancy_limit_shared_mem",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes_op_read.sum",
    "dram__bytes_op_write.sum",
    "lts__t_bytes.sum",
    "sm__inst_executed_pipe_tensor.sum",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__sass_thread_inst_executed_op_ffma_pred_on.sum",
    "sm__inst_executed_pipe_alu.sum",
    *(
        f"smsp__warp_issue_stalled_{k}_per_warp_active.pct"
        for k in (
            "barrier",
            "long_scoreboard",
            "short_scoreboard",
            "math_pipe_throttle",
            "wait",
            "not_selected",
            "mio_throttle",
            "lg_throttle",
        )
    ),
)


def workload(experiment, data):
    sys.path.insert(0, str(experiment.resolve()))
    import ember
    import train
    from loader import Dataset
    from torch_train import SEED, BATCH, SIZE, LR, digest
    import ctypes

    if hasattr(ctypes.CDLL(ember._ext.__file__), "spark_push"):
        raise RuntimeError("Use the stock Ember package without Spark hooks")
    dataset = Dataset(data, "train", SIZE, pilot=False)
    order = train.order_for_epoch(len(dataset), SEED, 1)
    model = train.build_model(SIZE, SEED)
    initial = digest(model.state_dict())
    step = train.Batch(
        model, SIZE, BATCH, ember.optim.SGD(model.parameters(), lr=LR), graph=False
    )
    for indices in order[: 3 * BATCH].reshape(3, BATCH):
        loss, pred = step(*dataset.batch(indices))
        if not math.isfinite(loss) or len(pred) != BATCH:
            raise RuntimeError("Bad training output")
    if digest(model.state_dict()) == initial:
        raise RuntimeError("No parameter update")
    print("verified", ember.__version__, dataset.manifest_sha256, initial)


def main():
    if len(sys.argv) == 4 and sys.argv[3] == "--workload":
        workload(*map(Path, sys.argv[1:3]))
        return
    if len(sys.argv) != 3:
        raise SystemExit("usage: oi20.py EMBER_OPENIMAGES_DIR DATA_ROOT")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "report.csv"
        cmd = [
            "ncu",
            "--kernel-name",
            "regex:^(" + "|".join(SYMBOLS.values()) + ")$",
            "--launch-skip",
            str(2 * len(SYMBOLS)),
            "--launch-count",
            str(len(SYMBOLS)),
            "--metrics",
            ",".join(METRICS),
            "--print-units",
            "base",
            "--csv",
            "--page",
            "raw",
            "--log-file",
            str(path),
            sys.executable,
            *sys.argv,
            "--workload",
        ]
        proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE)
        lines = path.read_text().splitlines()
        start = next(
            (i for i, line in enumerate(lines) if line.startswith('"ID",')), None
        )
        if proc.returncode or start is None or "verified " not in proc.stdout:
            raise SystemExit(proc.stdout[-400:] + str(lines[-5:])[:600])
        rows = csv.reader(lines[start:])
        header = next(rows)
        units = dict(zip(header, next(rows)))
        data = {}
        for row in rows:
            if not row or not row[0].isdigit():
                continue
            fields = dict(zip(header, row))
            name = fields["Kernel Name"]
            if name in data:
                raise RuntimeError(f"Duplicate symbol {name}")
            data[name] = {
                k: float(fields[k].replace(",", ""))
                if fields.get(k) not in (None, "n/a", "")
                else None
                for k in METRICS
            }
        if set(data) != set(SYMBOLS.values()):
            raise RuntimeError(f"Unexpected symbols {list(data)}")
        missing = {
            name: [k for k, v in values.items() if v is None or not math.isfinite(v)]
            for name, values in data.items()
        }
        if any(missing.values()):
            raise RuntimeError(f"Missing counter data {missing}")
        print(
            json.dumps(
                dict(
                    validation=proc.stdout.strip(),
                    symbols=SYMBOLS,
                    gpu=fields.get("device__attribute_display_name"),
                    compute_capability=fields.get("CC"),
                    units={k: units.get(k) for k in METRICS},
                    measurements={label: data[name] for label, name in SYMBOLS.items()},
                ),
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
