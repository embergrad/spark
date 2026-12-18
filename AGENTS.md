# Working on Spark

Spark is a local profiler for training workloads. Start with [README.md](README.md)
for commands and [ROADMAP.md](ROADMAP.md) for open work. Run checks from this root.

## Where to work

- `dashboard/serve.py` discovers runs and serves local files on loopback.
  `dashboard/app.js` maps records to charts and tables. Preserve older logs,
  partial last lines during live writes, and direct links to grouped runs.
- `telemetry/sample.py` samples the GPU independently of the training process.
  Preserve timestamps, device identity, units and null readings.
- `native/spark.h` and `native/spark.cpp` define the C ABI and CUPTI collector.
  Keep operation IDs compatible with `ember/_spark.mojo` in Ember and preserve
  dynamic formula labels, unknown IDs and graph replay attribution.
  See [native/README.md](native/README.md) for capture and validation.
- `examples/` contains Ember workloads. `overhead/` measures profiling costs.
  `counters/` uses Nsight Compute separately and requires counter access.

## Recording and interpreting runs

Use a fresh directory per run under the watched root, optionally one group deep.
For local Ember experiments the usual command is
`python3 dashboard/serve.py --runs ~/dev/data/openimages/runs`.
Check `http://127.0.0.1:8765/?run=GROUP%2FRUN&tab=metrics` against the files.

- Stream training events to `metrics.jsonl` and telemetry to `gpu.jsonl`.
  Preserve run configuration, step or epoch, split, learning rate, loss,
  quality metrics, sample counts, elapsed time and completion status when
  available. Keep inference throughput distinct from end-to-end throughput.
- Use short `trace.jsonl` windows for attribution. Check counts, drops, errors
  and unassigned kernels. Overlapping GPU durations can exceed wall time.
  Compare speed with warmed, synchronized, untraced controls in balanced order.
- Use `EMBER_ROOT` for the separate Ember checkout. Build instrumented Python
  targets in fresh directories with `native/build_python.sh`. Use the same
  SDK launcher and absolute collector path at build and runtime. Keep ordinary
  installs separate. Keep local measurements and binaries out of Git.

## Targeted checks

Run the checks relevant to the change. These run without a GPU.

```sh
python3 -m unittest discover -s native
python3 -m unittest discover -s dashboard
node dashboard/test_app.js
```

For collector changes with CUDA and CUPTI available, run `native/build.sh`
then `python3 native/check_names.py`. Validate a representative trace with
`python3 native/validate.py TRACE.jsonl` and inspect it with
`python3 native/report.py TRACE.jsonl`. Report any unavailable checks.
