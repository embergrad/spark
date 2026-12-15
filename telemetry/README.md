# GPU telemetry

From the repository root, use Python 3.8+ and an NVIDIA driver with
`nvidia-smi` on PATH or in `/usr/lib/wsl/lib`. No Python packages are needed.

```sh
python3 telemetry/sample.py
mkdir -p runs
python3 telemetry/sample.py --interval 1 --count 30 > runs/gpu.jsonl
```

The default is one round. Use `--count 0` for continuous sampling until Ctrl+C.
Each round emits one flushed JSON object per visible GPU, with a shared UTC
timestamp at query completion. Keep the UUID private when sharing results.
Device indices can change across boots.

- Clocks use MHz, power uses watts, VRAM uses MiB and temperature uses °C.
  Memory utilization measures activity over the driver's sampling period.
  For capacity usage use `vram_used_mib` and `vram_total_mib`.
- Temperature, P-state and volatile uncorrected ECC count are partial health
  indicators. A missing reading is `null`, including unsupported fields and
  driver errors for individual values. It cannot establish device health.
- Older drivers may reject a whole query. On the first round the tool checks
  fields individually and retries with the supported subset. A missing tool,
  timeout, malformed response or failed subsequent query exits nonzero with a
  diagnostic on stderr.
- Each round runs a subprocess. Polling cadence is best effort. Driver sampling
  windows, other GPU users and WSL affect readings. These device-wide samples
  cannot establish kernel durations, ownership, or per-step energy use.
  Measure overhead before using the sampler in a benchmark.
