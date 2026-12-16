# Measure CUDA transfers

Set `SPARK_MEMCPY=1` before `spark_start` to enable CUPTI memcpy activity.
Use a fresh output directory for each trace. The collector writes
`memcpy.jsonl` beside `SPARK_TRACE`, overwriting any previous sidecar.
Leave the variable unset for kernel-only collection. The C ABI and kernel
trace schema are unchanged. Rebuild `native/libspark.so` with
`native/build.sh` before use.

Each `memcpy` row records direction, byte count, CUPTI memory kind codes,
device, stream, graph and node IDs, driver and runtime correlation IDs,
step ID and device start/end/duration in ns. A zero step ID means no step
correlation was found. The final summary records copies, directly scoped
copies, dropped activity records and failure status. These records cover
CUPTI_ACTIVITY_KIND_MEMCPY. A copy performed by a CUDA kernel belongs in
the kernel trace. Host staging, CPU layout conversions, memset, separate
peer-copy activities and implicit page migration are outside this metric.

## Compare matched steps

Run from the Spark checkout. The following example assumes the local
OI-20 experiment's `profile_steps.py`, initialization file and instrumented
Ember Python package linked against this checkout's collector. The runtime
paths are local examples. The runner sets `SPARK_TRACE` itself.

```bash
native/build.sh
spark=$PWD
d=~/dev/data/openimages
r=$d/runs
export SPARK_MEMCPY=1 TORCHINDUCTOR_COMPILE_THREADS=3
common=(--init "$d/runtime/torch-smoke.fLzRMY/initial.npz"
        --spark-lib "$spark/native/libspark.so" --warmup 48 --steps 32)
cd "$EMBER_ROOT/experiments/openimages"
PYTHONPATH="$d/runtime/spark-oi20" python profile_steps.py --backend ember \
  --run-dir "$r/profile-ember-copy-v3" "${common[@]}"
python profile_steps.py --backend torch --layout cl \
  --run-dir "$r/profile-torch-cl-copy-v3" "${common[@]}"
cd "$spark"
python3 native/compare_copies.py "$r"/profile-{ember,torch-cl}-copy-v3
```

Analysis is CPU-only. Use `--json` for per-step data and means and medians
in ns. The tool performs the [kernel comparison](TRACE_COMPARISON.md)
checks, then validates each sidecar against the corresponding
`steps.jsonl` CUPTI clock windows. Only use it with an isolated workload,
one synchronized step at a time and no unrelated CUDA work. It rejects
overlapping windows, mismatched device or step IDs, and copies crossing a
window boundary. A copy with zero step ID must fit entirely inside exactly
one window. Such assignments count as **inferred**. The raw trace stays
unchanged.

## OI-20 copy diagnostic

Single RTX 5060 Ti in WSL2. Ember 0.4.6 graph and PyTorch 2.15.0+cu132
reduce-overhead with channels-last device tensors, BF16 and 128 samples
per step. Each backend traced steps 49–80 of epoch one. Complete kernel
and memcpy traces, no dropped records. The synchronized call excludes
batch loading. All values are means per step.

| Metric | Ember | PyTorch |
|---|---:|---:|
| H2D count / bytes | 2 / 25,166,336 | 2 / 25,166,848 |
| D2H count / bytes | 2 / 10,244 | 2 / 10,244 |
| D2D count / bytes | 0 / 0 | 4 / 25,171,972 |
| H2D µs | 1,618.4 | 1,677.2 |
| D2H µs | 3.0 | 2.9 |
| D2D µs | 0 | 113.6 |
| Kernel union µs | 6,080.2 | 7,881.0 |
| Transfer union µs | 1,621.4 | 1,793.7 |
| Kernel and transfer overlap µs | 0 | 0 |
| Transfer and transfer overlap µs | 0 | 0 |
| Internal gaps µs | 228.6 | 505.1 |
| Outside span µs | 175.7 | 216.3 |
| Synchronized call µs | 8,105.9 | 10,396.1 |

All 128 Ember copies and 192 of 256 PyTorch copies had explicit step IDs.
For PyTorch, the 4-byte and 5,120-byte D2D copies each step used unique
window attribution. Device timing covers the recorded interval only. The
2.290 ms mean call difference includes 1.801 ms of additional kernel
coverage and 0.172 ms of additional transfer coverage. No kernel and
transfer intervals overlapped on these steps. Internal gaps are uncovered
intervals between first and last device activities. Outside span subtracts
that first-to-last duration from host call time. Neither residual establishes
CPU time or GPU idleness. These short traces cannot predict the benefit of
overlapping future batches.
