# Spark roadmap

## Proof of concept

Close each gate with a reproducible command, environment and evidence. Record
unsupported features and unresolved attribution explicitly. An API call returning
success alone does not close a gate.

| Gate | Evidence and remaining work |
| --- | --- |
| Native timing | Verified device timestamps and output correctness for [4,000 Mojo-launched kernels](README.md#gpu-trace-check) with zero drops. |
| Attribution | [Automatic labels](examples/auto.md) and explicit step IDs covered 42 kernels in four alternating steps. The [CNN smoke test](native/README.md#python-cnn-training-window) added four operation labels. Investigate the remaining unlabeled launches and measure CPU enqueue time separately. |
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

## OI-20 training experiment with Ember

This experiment tests Spark on a sustained training workload. It runs alongside
the version milestones below and does not gate a release. Ember owns dataset
preparation, loading, training and checkpoint correctness. Spark records the
configuration, training metrics, device samples and short diagnostic traces.

**Subset only.** Prepare only the Open Images records and images needed for
OI-20. Use 20 classes and single-object RGB crops at 128 × 128 pixels, with
50,000 training, 5,000 validation and 5,000 test crops. OI-Small selects 5,000
training and 500 validation crops from the corresponding OI-20 splits. Use
the same crops at 64 × 64 for initial checks and 128 × 128 for the timing
estimate. Keep the test split held out until final evaluation. Keep images
and captures local.

| Phase | Work and evidence |
| --- | --- |
| 1 | Inspect annotations and build a deterministic subset generator in Ember. Record the seed, manifest hash and split counts so Spark can identify the dataset across runs. |
| 2 | Build binary shards and a batch loader. Check decoded batches against the manifest and measure loading time separately from GPU execution. |
| 3 | Implement the RGB CNN in Ember. Record the model revision, mixed BF16 precision, batch size 128, SGD settings and cross-entropy loss. |
| 4 | Verify checkpoint and resume against uninterrupted training. Preserve the step and epoch in Spark so resumed runs can be interpreted without double counting. |
| 5 | Complete for the [tiny Python traces](native/README.md#python-cnn-training-window). Steps 2 and 3 covered all kernels. Eager had 118 labeled and 42 step-only kernels. All 164 graph kernels had replay labels. Neither trace dropped records. |
| 6 | Build the Spark 0.1 local dashboard for run history, training and validation metrics, throughput and GPU telemetry. Show gaps where samples are unavailable. |
| 7 | Check correctness on OI-Small and calibrate throughput at both resolutions. Present the OI-20 runtime estimate below for review before starting sustained training. |
| 8 | Only after review and approval, run the full 25 epochs on OI-20. Record actual elapsed time, validation results, checkpoint costs and any interruptions alongside the estimate. |
| 9 | Compare Ember with PyTorch eager and compiled runs using the same data, model, precision and training schedule. Separate compilation and warmup from steady-state throughput. |

### Pilot review

Phases 1–7 reached the review point. The nested pilot uses 5,000 training
and 500 validation images at both resolutions. The GPU training loop logs
split metrics and checkpoint timing. Short eager and graph traces record
step IDs separately from the calibration runs. Inspect them in the
[local dashboard](README.md#local-dashboard).

The five-epoch 128 px graph pilot on the RTX 5060 Ti reached 18.8%
validation accuracy. Its four steady epochs project 92.65 seconds for
25 epochs including validation and checkpoints, with a 92.34–95.50 second
range from the observed epochs. The projection including a final test
is 92.88 seconds. These figures assume the same throughput at full scale
and exclude downloading and preparing the remaining images.

**Pause before phase 8.** Review the estimate and obtain approval before
fetching the remaining images or running the full experiment. The
full-data evaluation and matched PyTorch comparison remain open.

### Preflight before phase 8

Use the measured 128 × 128 end-to-end training and validation rates on the
target GPU. Include loading and monitoring in these rates. For validation
once per epoch, estimate seconds as
`25 × (50,000 / train_images_per_second + 5,000 / validation_images_per_second)`
plus startup, checkpoint time at the planned cadence and any final evaluation.
Adjust for partial batches and the actual evaluation schedule. Report the
observed rate range, projected wall time and assumptions for review. Keep
short traces separate from this estimate. A 64 × 64 run alone cannot support
the projection.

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
