# Spark

Spark is a local profiling experiment for ML training. The goal is to follow
a slow training step from its metrics through Ember operations to the CUDA
kernels that ran on the GPU. The basic example
adds operation labels in the caller. A separate example uses opt-in Ember
hooks to label kernels automatically within explicit training steps.

## Local job queue

Spark posts to the installed `ember-queue` on Linux/WSL. It never starts a
dispatcher. Use the **same absolute `EMBER_QUEUE_STATE`** as the dispatcher
in the submitting shell and the dashboard's environment. Without it, Spark
won't submit jobs and the dashboard can still display ordinary runs.
See [WSL startup and handover](wsl/README.md) before enabling anything.

After handover, add the Spark checkout to `PATH` or invoke its `spark`
executable directly. From the workload checkout, for example:

```sh
export EMBER_QUEUE_STATE="$HOME/.local/state/ember-pc"
export PATH="$HOME/dev/spark:$PATH"
spark submit --title 'Optimizer CPU checks' --kind check --gpu masked \
  -- 'cd test && uv run python run.py --filter optimizer_state'
spark jobs
spark status j0001  # substitute the ID printed by submit
```

Use `--json` on any command for the same snapshot in a thread. Put options
before `--`. Submission defaults to the current checkout's committed `HEAD`,
the current user, `stock-1.3.0`, `alpha`, **timed** and **GPU masked**.
Use `--by`, `--worktree`, `--rev` and `--toolchain` to specify another
owner or build. Use `--gpu visible` for GPU work. Submit a whole training
command or paired benchmark as one timed job so builds cannot overlap it.
Only trusted local users should submit: the worker runs shell commands as
its own user. Do not put secrets in job records.

Open **Jobs** (`/?jobs`) for a read-only snapshot. Refresh manually. A stopped
dispatcher leaves jobs queued. Ready positions exclude the running job and
follow `alpha`, `sdk`, `stable`, `other`, then job ID. Repeat `--after ID` to
require multiple successful jobs. A failed, cancelled, interrupted, missing
or blocked prerequisite blocks its dependent; resubmit it with new prerequisites.
The list includes the last 15 outcomes. Open `/?jobs=j0001` for an older ID.
Use `ember-queue log ID` in the same shell to read the log.

Write attempts beneath `"$EMBER_QUEUE_RESULTS/$SPARK_JOB_RUNS"` (default
`out/runs` inside the job results). For a release runner with `--out
"$EMBER_QUEUE_RESULTS/api"`, pass `--runs api/runs` to `spark submit`.
After completion, job details link each direct or grouped run in that folder
and show the sibling `report.json` verdict separately from the job outcome.
These links read the original files, without moving them into the global
history. During a timing reservation, ordinary run pages stop refreshing;
choose **Resume** afterwards. The runner's own private dashboard stays live.

## Local dashboard

Run `python3 dashboard/serve.py --runs ~/dev/data/openimages/runs`
and open [Spark on localhost](http://127.0.0.1:8765/). The server binds to
IPv4 loopback, uses the Python standard library and reads files locally.
Choose another port with `--port`. Stop a foreground instance with Ctrl+C.

Use one subdirectory per run, optionally inside one group folder. A group
without logs exposes its immediate child runs as `group/run`. Hidden
directories and symlinks are skipped. Spark discovers `metrics.jsonl`, `gpu.jsonl`
(or `telemetry.jsonl`) and optional `trace.jsonl`. Place only trusted local
logs here.

The home page is a table of every run with its status, framework, dataset
and model, best quality metric, median train images/s, wall time,
captured files and start time. Search by name, status, framework, dataset or model, narrow
the table with the Status, Framework, Dataset and Captures filters, sort by
any column, and expand a group to see its runs. Tick two runs and choose
**Compare these two** to open the first with the second as its baseline.
The server caches each run's summary until its metrics file changes.

A run link uses `?run=folder-name`. The run page opens with a header of
facts (framework, model, dataset, precision, batch, progress, wall time and
outcome) and tabs for Training, Metrics, GPU, Kernels, Controls and Run
details. A capture without metrics opens on Kernels or GPU. The open tab checks for
changes every three seconds. Pause updates to inspect a point with the
pointer or focus a chart and use the arrow keys. A link opened before
the run starts waits for that directory. Append `&tab=gpu` to open GPU
telemetry directly.

Training and GPU compare the run with a baseline. Spark suggests a completed
run without schema problems that has the same dataset, model, seed and
every shared setting on another framework, then another mode of the same
framework, then another build or version. Repeats of the same build are not
suggested. The picker above the charts says why it chose the run and lists
other matched runs and unmatched runs on the same dataset. Choose another to
add `&base=group%2Frun` to the link, or `&base=none` to hide the baseline.
When nothing matches, the run shows no baseline.

The dashboard is light by default. The theme button in the top bar
switches to dark, and the browser remembers the choice.

Filter by the **Failed** or **Possibly interrupted** status, or search for
`failed` or `interrupted`, to find recorded failures and interruptions.
The last `end` event takes priority over test scores.
Legacy ends without a status and standalone detection test results count
as completed. Without an end, the badge changes from **In progress** to
**Possibly interrupted** after 30 seconds without metrics. This checks
timestamps, not process health. A trace or GPU log alone is a **Capture**.

For live Ember detection runs, start the server as above, export
`SPARK_ROOT` pointing to this checkout and run Ember's
`experiments/yolo/quality_run.sh` with a fresh directory directly inside
the watched folder. The training script streams epoch metrics while
Spark samples the GPU into the same folder. The dashboard reads both
files without modifying training state.

- **Training** starts with a table of best and final validation scores,
  lowest validation loss, median images/s, wall time and compile time, with
  the baseline and the difference when one is set. Charts show train and
  validation loss, accuracy, throughput, loading time, class recall and
  optional OI-20 duration estimates, with the baseline dashed.
  For detection runs, it shows train loss, validation mAP50, precision and
  recall at the logged score threshold, per-class AP50 and train images/s.
  Throughput falls back to samples divided by split wall time. Validation
  points appear only for measured epochs. An optional `diagnostics.jsonl`
  with a validation summary for the best checkpoint adds small-object AP,
  recall at one false positive per image and false positives at 15% recall.
- **Metrics** exposes numeric fields by event and epoch or step. Select
  a metric to plot its history or inspect a record with its original JSON.
  End-to-end throughput uses samples divided by split duration. Inference
  throughput uses samples divided by the sum of inference durations, excluding
  loading and postprocessing. Open `?run=folder-name&tab=metrics` directly.
  Active tabs check for changed dashboard assets every 15 seconds and
  reload the selected run and section when needed.
- **GPU** shows the full sample window for one GPU in seconds since the run
  started, including any samples outside training, with the logged run shaded
  and medians taken inside it. The baseline is dashed and aligned at its own
  start. Missing readings leave gaps.
- **Kernels** groups a short trace by operation, graph node and kernel,
  with each operation's share of kernel time as a bar. Expand an operation
  to see its kernels. Select one step, or view all steps; with two to four
  steps, each gets a column and the table shows the change from the first
  step to the last. Kernels without operation labels are counted.
- **Run details** shows repository revisions, framework, compiler evidence,
  hardware, dataset, seed, resume state, outcome and checkpoint costs.
- **Controls** links untraced timings to their target and compares matched
  steady windows. Open `?run=group%2Frun&tab=controls` to inspect a group member.

New producers should use the [v2 run format](dashboard/RUN_SCHEMA.md).
The dashboard still reads unversioned and v1 logs in place. It shows schema
warnings and raw events for unsupported versions or invalid v2 records.
Runs that lack only compiler evidence or dataset fields keep their charts
below the warning.
After timing, import an untraced run from outside the watched root:

```sh
python3 dashboard/import_control.py timings.jsonl --runs ~/dev/data/openimages/runs --control-for "$TARGET_ID"
```

The dashboard reads changed files in full. Keep traces short and keep the
server local. The [roadmap](ROADMAP.md) pauses the OI-20 experiment for
review before the full training run.

## Sample the GPU

With Python 3 and NVIDIA drivers on Linux or WSL, run the following command from the repository root.

```sh
python3 telemetry/sample.py --count 5 --interval 1
```

This emits one JSON line per GPU per round. Unsupported metrics appear as
`null`. See [telemetry](telemetry/README.md) for units and sampling limits.

## Trace Ember operations

Use a CUDA GPU, CUDA 13.3 with CUPTI headers and library, a C++17 compiler,
Mojo on PATH and a compatible [Ember checkout](https://github.com/embergrad/ember).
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

See [Python CNN tracing](native/README.md#python-cnn-training-window)
for an isolated build and a 12-example OI-Small smoke test. The eager
trace distinguishes convolution and pooling forward and backward kernels.
Graph replays share the replay label.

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
