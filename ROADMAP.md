# Spark roadmap

## Proof of concept

Close each gate with a reproducible command, environment and evidence. Record
unsupported features and unresolved attribution explicitly. An API call returning
success alone does not close a gate.

| Gate | Evidence and remaining work |
| --- | --- |
| Native timing | Verified device timestamps and output correctness for [4,000 Mojo-launched kernels](README.md#gpu-trace-check) with zero drops. |
| Attribution | [Automatic labels](examples/auto.md) and explicit step IDs covered 42 kernels in four alternating steps. Extend hooks beyond the five eager operations, test unmatched GPU launches and measure CPU enqueue time separately. |
| Telemetry | Verified two timestamped samples with `python3 telemetry/sample.py --count 2 --interval 0.5` on an RTX 5060 Ti under WSL. Temperature, clocks, power, VRAM and utilization were present. Unavailable ECC was null. Verify identity on multi-device systems before joining streams. |
| Fusion | [Fused map](examples/fused.sh) verified 4,096 outputs and one correlated kernel with zero drops on the same GPU. The caller labels square and increment together. Automatic contributor mapping remains open. |
| Graph replay | Verified 1,000 replays after capture, two distinct nodes per replay and matching eager and graph outputs. The [training trace](native/README.md#inspect-training-steps) also verified stable node IDs on two 11-node replays. Capture-phase tracing and mapping individual nodes back to operations remain open. |
| Hardware counters | [Nsight Compute probe](counters/README.md) verified six metrics on one warmup GEMM under WSL. Verify other devices and permission failures, select kernels by launch, measure FLOPs and calibrate bandwidth and compute ceilings before roofline analysis. |
| Overhead | [Ten pairs per mode](overhead/README.md) verified monitor sampling and trace attribution. Both intervals include zero. The monitor interval reaches +6.914%, leaving the sub-1% target open. |

## Measurement protocol

1. Record GPU, driver, OS, compiler, Ember and Spark revisions, workload,
   input shapes, precision, seed, batch size, sampling interval and power settings.
   Fix the workload and avoid competing GPU activity.
2. Use the same binary and inputs. Warm up allocation, compilation, kernels and
   graph capture. Synchronize before timing and at the end of the measured loop.
   Validate outputs separately. Include ongoing logging during the loop and
   report setup, flush and teardown costs separately.
3. Alternate control and monitor order across at least ten paired runs. Time
   enough steps for many sampling intervals. Repeat separately for tracing,
   stating the window length and record loss. Keep raw paired times.
4. Calculate each pair's overhead as
   `100 * (instrumented_seconds / control_seconds - 1)`. Report median,
   spread and a 95% bootstrap confidence interval for the median. Target less
   than 1% for monitor mode. If the upper bound crosses 1%, collect more evidence
   before claiming the target. A single control/trace pair is a smoke test.

## Planned milestones

| Version | Scope |
| --- | --- |
| 0.1 | Local experiment history, training metrics, GPU telemetry and dashboard |
| 0.2 | Optional Ember hooks for operation timings and memory tracking |
| 0.3 | CUPTI timeline with step and operation correlation, trace export |
| 0.4 | Versioned benchmark comparisons and regression reporting |
| 0.5 | Hardware counters and roofline analysis on hosts with profiling access |
| 0.6 | Matched PyTorch workloads and cross-framework comparison |
| 1.0 | Stable SDK, documented compatibility, packaging and distribution |
