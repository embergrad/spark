# NVIDIA hardware counter probe

See [the OI-20 RGB convolution probe](OI20.md) for a stock Ember training example.

Run from the Spark repository root on a CUDA host with Nsight Compute
(`ncu`) and a working [native example](../native/README.md). If
`build/ember_gpu` already exists, only the last command is needed.

```sh
native/build.sh
EMBER_ROOT=/path/to/ember examples/run_ember.sh
python3 counters/probe.py
```

The probe runs the example in control mode so Spark's CUPTI collector
stays inactive. It selects the first kernel matching `.*gemm.*` in
the process, the warmup 512 × 512 FP32 matrix multiplication. The workload
checks the outputs. Nsight Compute may replay work and change cache or
clock conditions. Use a separate run for timing. Do not combine this
probe with another profiler.

A JSON result with `status` equal to `available` means all six counters
returned finite numbers and maximum SM cycles were positive. Every other
status exits nonzero. `partial` lists unavailable metrics. `permission_denied`
means Nsight Compute reported `ERR_NVGPUCTRPERM`. A successful CUPTI activity
trace alone cannot establish counter access. The probe leaves permissions
and system settings unchanged.

## One verified sample

WSL2, GeForce RTX 5060 Ti (compute capability 12.0), driver 621.40,
CUDA 13.3, Nsight Compute 2026.2.1, Mojo 1.2.0, Ember checkout `ccda327`.
These observations verify collection for one kernel on this host.

| Counter | Observed | Interpretation |
| --- | ---: | --- |
| `sm__cycles_elapsed.max` | 69,490 | Maximum elapsed cycles across SMs |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed` | 55.85% | SM throughput relative to sustained peak |
| `dram__bytes_op_read.sum` | 2,136,576 B | DRAM reads |
| `dram__bytes_op_write.sum` | 0 B | DRAM writes during this kernel |
| `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed` | 17.77% | DRAM throughput relative to sustained peak |
| `lts__t_bytes.sum` | 21,215,488 B | Bytes requested at L2 |

The kernel produces an output even when no DRAM writes are observed.
Stores can remain cached and reach DRAM later. L2 traffic and DRAM traffic
are different views of the memory hierarchy and should not be added.
The percentages alone cannot establish a bottleneck, occupancy or achieved
FLOP/s. The sample does not cover the rest of the training step.
