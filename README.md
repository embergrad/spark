# Spark

Spark is a local profiling experiment for ML training. The goal is to follow
a slow training step from its metrics through Ember operations to the CUDA
kernels that ran on the GPU. The basic example
adds operation labels in the caller. A separate example uses opt-in Ember
hooks to label kernels automatically within explicit training steps.

Device samples provide context, CUPTI traces measure kernel durations and
an isolated Nsight Compute probe checks hardware counter access. Joining
device samples to training steps, the dashboard and automated comparisons
are planned in the [roadmap](ROADMAP.md).

## Sample the GPU

With Python 3 and NVIDIA drivers on Linux or WSL, run the following command from the repository root.

```sh
python3 telemetry/sample.py --count 5 --interval 1
```

This emits one JSON line per GPU per round. Unsupported metrics appear as
`null`. See [telemetry](telemetry/README.md) for units and sampling limits.

## Trace Ember operations

Use a CUDA GPU, CUDA 13.3 with CUPTI headers and library, a C++17 compiler,
Mojo on PATH and a compatible [Ember checkout](https://github.com/nico-byte/ember).
Set `CUDA_HOME` if the toolkit is outside `/usr/local/cuda`.

```sh
native/build.sh
EMBER_ROOT=/path/to/ember examples/run_ember.sh
python3 native/validate.py build/ember.jsonl --ember-iterations 50
python3 native/report.py build/ember.jsonl
```

The example builds one Mojo executable and runs a control and a trace. Each
iteration performs a 512 × 512 FP32 matrix multiplication and in-place ReLU,
then replays a graph containing both operations. The program checks outputs
and reports warm loop wall time through the final synchronization. Set
`ITERATIONS` to change the default 50 iterations and `SPARK_TRACE` to change the
default output `build/ember.jsonl`. Use a fresh path for each run.

The operation IDs label `matmul_into` (1), `relu_` (2) and graph replay (3).
They repeat across iterations. Graph nodes share the replay label. The native
collector assumes one session and one instrumented host thread. It buffers
records until stop, so keep traces short. Kernel durations exclude CPU gaps
and may overlap. Summing them cannot recover wall time.

The [native collector](native/README.md) reports kernel counts, median,
p95 and summed duration. It separates graph nodes by graph and node ID.
Match `--ember-iterations` to the run length. Omit it for other workloads.

See the [Ember examples](examples/README.md) for paired diagnostic runs.
To check fusion, run `EMBER_ROOT=/path/to/ember examples/fused.sh` after the
native build. It verifies all 4,096 outputs of `x * x + 1` and expects exactly
one kernel under the caller-provided label `square_plus_one`.

### GPU trace check

On an RTX 5060 Ti under WSL2 with driver 621.40, CUDA 13.3, CUPTI 2026.2.1,
Mojo 1.2.0 and Ember checkout `ccda327`, 1,000 iterations yielded 4,000
correlated kernels and zero drops. The workload checked both outputs.
Each replay had one CUDA correlation ID and two distinct node IDs.
Reproduce after building the collector with the command above.

```sh
EMBER_ROOT=/path/to/ember ITERATIONS=1000 SPARK_TRACE="$PWD/build/native-stress.jsonl" examples/run_ember.sh
python3 native/validate.py build/native-stress.jsonl --ember-iterations 1000
python3 native/report.py build/native-stress.jsonl
```

## Trace training steps

With [instrumented Ember sources](examples/auto.md), run the following
after `native/build.sh`. The caller marks each step. The opt-in Ember hooks
label selected operations within it.

```sh
EMBER_ROOT=/path/to/instrumented/ember examples/auto.sh
python3 native/report.py build/auto.jsonl --step 2
```

On the same GPU, four alternating eager and replay steps produced 42 kernels
with both step and operation IDs, zero dropped records and correct values for
all 256 parameters. Eager steps covered matmul, ReLU, MSE, backward and SGD.
Graph nodes retain the replay label. See [step validation](native/README.md#inspect-training-steps)
for the scope of the checks. Run CPU-only validator tests with
`python3 -m unittest discover -s native`.

## Check hardware counters

After building the basic Ember example, run `python3 counters/probe.py`.
The [counter probe](counters/README.md) runs Nsight Compute separately on
one warmup GEMM in control mode. All six requested SM, L2 and DRAM metrics
were available on the RTX 5060 Ti. Counter permissions and supported metric
names vary by host. A successful activity trace alone cannot verify them.

## Operating modes and privacy

- **Monitor** periodically samples the device. The [paired measurements](overhead/README.md)
  leave the less-than-1% overhead target open.
- **Trace** captures a short window of launches for inspection. The [trace experiment](overhead/README.md)
  measures the loop, collector setup and flush separately.
- **Profile** currently probes one kernel. General counter collection and
  roofline analysis remain open.

Keep captures local in `runs/` or `build/`. GPU UUIDs, timestamps, kernel names,
operation labels and workload shapes may identify a machine or reveal model
details. Review and redact before sharing. Git ignores common capture files,
but custom destinations may still be tracked.
