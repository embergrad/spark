# Native GPU activity tracing

See [matched step comparisons](TRACE_COMPARISON.md) for the CPU-only analysis tool and OI-20 layout experiment.

To measure host and device transfers alongside kernel activity, see [optional memcpy sidecars](MEMCPY.md).

Spark records individual CUDA kernel executions with CUPTI Activity.
The collector builds with GCC independently of Mojo. The WSL2 examples
use a GeForce RTX 5060 Ti, the CUDA 13.3 toolkit and Python 3. The collector
reads `CUpti_ActivityKernel12` and needs matching CUPTI headers and library.
It does not request hardware counters. The CUDA driver must allow
activity tracing.

## Run the Ember example

Run these commands from the Spark repository root with Mojo on PATH.
The default Ember checkout is `/mnt/c/dev/mojo-torch`. Set `EMBER_ROOT`
for a different checkout or `CUDA_HOME` for another toolkit location.

```bash
native/build.sh
SPARK_TRACE="$PWD/build/ember.jsonl" ITERATIONS=50 examples/run_ember.sh
python3 native/validate.py build/ember.jsonl --ember-iterations 50
python3 native/report.py build/ember.jsonl
```

Omit `--ember-iterations` for generic integrity checks. With that option
the validator additionally expects one eager matrix multiplication, one
eager ReLU and one graph replay with two distinct CUDA nodes per iteration.

### Compare stock Mojo builds

Use the same dual-compatible Ember revision for stock Mojo 1.2.0 with MAX
26.7.0 and stock Mojo 1.3.0 with MAX 26.8.0. Ember 0.5.4-alpha.1 itself
targets the latter pair. For each arm use a separate Spark checkout, stock
environment, `MODULAR_CACHE_DIR` and fresh `SPARK_TRACE` path. Unset
`MODULAR_MOJO_MAX_DRIVER_PATH` and `EMBER_MAP_BACKEND`. Record the actual
[driver and build identity](../dashboard/RUN_SCHEMA.md) for each arm.

```sh
native/build.sh
python3 native/check_names.py
examples/auto.sh
python3 native/validate.py "$SPARK_TRACE" --training-steps 4
python3 native/report.py "$SPARK_TRACE"
```

Require zero drops and correct eager and graph attribution on each arm
before [checking the symbol mapping](TRACE_COMPARISON.md#compare-compiler-builds).

Keep the [optional Ember Mojo SDK 1.2.0+ember.5](https://github.com/nico-byte/modular/releases/tag/mojo/v1.2.0%2Bember.5)
separate. Use a compatible older Ember checkout with `python/ember_build.py`
and run, for example,
`ember-sdk exec bash examples/auto.sh`. The native examples and
`overhead/build.sh` use Ember's CLI to pair the active compiler with its
selected sources. Plain Mojo on PATH still works with older checkouts.

## Instrument another workload

Link `native/libspark.so` into the Mojo executable with
`-Xlinker "$PWD/native/libspark.so"`. Use the C ABI in [spark.h](spark.h)
via Mojo's `std.ffi.external_call`. Session and range functions return Int32
with zero for success. Name registration returns a UInt64 operation ID. Use a single tracing session per process and a
single host thread for these calls.

Operation pushes and pops are no-ops outside an active session, so
instrumented dispatches can run during warmup or graph capture.

1. Warm up and synchronize the device. Call `spark_start()`.
2. Optionally open a step with `spark_step_push(UInt64(1))`. Use a new
   positive ID for each step. Steps cannot nest.
3. Call `spark_push(UInt64(1))` on the thread that submits the operation.
4. Launch the work and call `spark_pop()`. Balance each push on the same thread.
5. Repeat for other operations. Close the step with `spark_step_pop()`
   after closing its operations. Synchronize before `spark_stop()`.

The built-in labels are 1 for matmul_into, 2 for relu_, 3 for graph_replay,
5 for backward, 6 for mse, 7 for sgd, 8–11 for convolution and pooling,
12 for clip_grad_norm_, 13 for clip_grad_value_, 14 for adam, 15 for rmsprop
and 16 for adagrad. Spark reserves 17 for `lr_scheduler`. Ember 0.5.4-alpha.1
does not emit it. Setting `SPARK_NAMES` replaces this table.
Set `SPARK_NAMES=1=matmul_into,2=relu_,3=graph_replay` to map positive
integer IDs to simple ASCII names without commas. Use `SPARK_TRACE`
to select a writable file. By default the collector overwrites
`spark.jsonl` in the current directory. Use a separate file for each run.

## Compiled formulas

With a [fresh instrumented Python build](#check-python-builds-with-both-compilers)
and Ember's compiled formula hooks, the eager dispatch of a function named
`affine_update` appears as `compile.affine_update`. Functions sharing a name
are grouped together. Lambdas use `compile.formula`. The same label covers a
formula's forward and backward kernels. A graph replay keeps its replay label.
Function names are recorded in traces, so avoid including private data in them.

Ember calls `spark_register_name(label, length)` once per loaded formula
variant, including disk cache hits. The collector copies 1–1024 bytes of
valid UTF-8 before or during a session and returns zero on failure. For
each launch, reuse the returned ID with `spark_push(id)` and `spark_pop()`.
No name lookup or hashing is needed on the dispatch path.

Set `SPARK_NAMES` before loading formulas and leave it unchanged. Registered
IDs use the low 30 bits of FNV-1a (32-bit) with bit 30 set. Linear probing
skips configured IDs and hash collisions, so compare labels across runs
when registration order may differ. Use IDs below 2³⁰ for manual ranges.
If a later change to `SPARK_NAMES` claims a registered ID, session startup fails.

After building the collector, run `python3 native/check_names.py` on an
NVIDIA GPU with compute capability 8.0 or newer to check built-in optimizer
labels, unknown IDs, name collisions, UTF-8 and JSON escaping on CUDA launches.
Rebuild instrumented targets in new directories whenever the linked collector changes.

## Read the trace

Each kernel record includes its name, device, stream, start and end
timestamps on the CUPTI clock and duration in nanoseconds.
`correlation_id` joins a CUDA launch to its host-side range.
`external_id` identifies the requested operation and may repeat.
A second CUPTI external correlation kind independently records `step_id`
for each kernel. This tracks the host submission step even if the kernel
finishes after the next step starts. An unmatched kernel has operation ID 0.
A kernel outside a step has step ID 0. Old traces omit step IDs. Unmapped operation names are null.
CUDA graph nodes share the replay's launch ID and operation label.
Use `graph_id` and `graph_node_id` to distinguish them.

The final summary records kernel count, correlated count, dropped
activity records and collection failure. Both scripts return nonzero
for missing summaries, empty traces, drops or collection errors.
The report groups individual kernel durations by operation, including
an unknown group, and computes median and nearest-rank p95. Each graph node
has its own row identified by graph ID and node ID. Sums count overlapping kernels separately
and exclude gaps. Measure wall time independently.

The collector retains kernel and correlation records in memory until
stop so it can join out-of-order activity buffers. Use short runs.
Avoid other CUPTI subscribers in the same process. Tracing can change
execution timing, so use untraced controls for speed comparisons.

## Inspect training steps

Use `python3 native/validate.py build/auto.jsonl --steps 4` to require all
kernels to belong to consecutive steps 1 through 4. Each launch must have a
consistent operation and step across its nodes. The summary field
`step_kernels` counts kernels assigned to steps, including those without an
operation. Use `python3 native/report.py build/auto.jsonl --step 2` to show
only the second step, or `--step 0` for kernels outside any step. The final
correlation and drop counts always cover the entire trace.

For `examples/auto.mojo`, run
`python3 native/validate.py build/auto.jsonl --training-steps 4`. This
also checks the five named eager operations on odd steps, one multi-node
graph launch on even steps and stable node IDs across replay. The observed
42 kernels comprised 10 on each eager step and 11 on each replay. Graph
nodes carry the replay label. The collector does not infer operation
names for individual graph nodes from their order.

## Python CNN training window

Use [Ember ec967d0](https://github.com/nico-byte/ember/commit/ec967d04c4043e637b0f0ce368a2b33bae8634cb)
for the OI-20 trainer and convolution hooks.
Prepare its OI-Small shards and activate a Python 3.11+ environment with Ember's
pinned Mojo and MAX versions plus NumPy. Use a fresh target directory to
keep the instrumented package separate from the normal install. From Spark:

```sh
export EMBER_ROOT=/absolute/path/to/ember
target="$HOME/ember-spark-python"
run="$PWD/runs/oi-window"
native/build_python.sh "$target"
PYTHONPATH="$target" python3 "$EMBER_ROOT/experiments/openimages/train.py" \
    --batch-size 4 --limit 12 --mode eager --trace-start 2 --trace-steps 2 \
    --spark-lib "$PWD/native/libspark.so" --run-dir "$run"
python3 native/validate.py "$run/trace.jsonl" --first-step 2 --steps 2
python3 native/report.py "$run/trace.jsonl" --step 2
```

The build copies Ember's Mojo and Python sources, then links the extension
to the absolute collector path with `EMBER_SPARK=1`. Rebuild in a new target
after changing source or moving the collector. Only the trainer command
selects this package. The trainer checks that the linked Spark library and
the ctypes handle refer to the same collector.

The window keeps global step IDs. In eager mode the innermost active range
labels each launch, including **conv2d** (8), **conv2d_backward** (9),
**max_pool2d** (10) and **max_pool2d_backward** (11). The convolution
gradient range groups input, weight and bias work and may include casts.
Some launches have a step but no operation label. In graph mode the replay
range takes precedence, so use eager mode to inspect individual operations.

On the WSL RTX 5060 Ti the tiny eager run recorded 160 kernels, all in
steps 2 and 3, with zero drops. Of these, 118 carried operation labels and
42 only had step IDs. Each step included three convolution forward, 16
convolution backward, three pooling forward and three pooling backward
kernels. These counts describe the tested shapes and device.

For paired diagnostic runs with telemetry, use a data root containing the
prepared OI-Small shards. These commands create two new run directories.
Keep existing runs intact by using fresh destinations.

```sh
examples/oi_smoke.sh "$target" "$HOME/dev/data/openimages"
```

Look under the data root in `runs/oi-small-trace-eager` and
`runs/oi-small-trace-graph`. Each has `metrics.jsonl`, `trace.jsonl` and
`gpu.jsonl`. Both runs use 12 training and 12 validation examples. The
graph trace on this device recorded 164 replay kernels with zero drops.
The requested 50 ms sampling period covers process startup as well as the
workload. Only one reading landed between the run and end events in each
test. These diagnostic samples cannot support throughput or power claims.

## Check Python builds with both compilers

This check pairs stock 1.2.0 with the historical 1.2.0+ember.5 SDK, not
two stock versions. For SDK support use
an Ember revision that defines `build_instrumented` in `python/ember_backend.py`.
Start in the Spark root with a stock Python environment, and install the
SDK following the linked release instructions. Put `ember-sdk` on PATH
or set `EMBER_SDK` to its absolute executable path.

```bash
export EMBER_ROOT=/absolute/path/to/ember
sdk=${EMBER_SDK:-ember-sdk}
mkdir -p build
native/build_python.sh "$PWD/build/stock"
"$sdk" exec bash native/build_python.sh "$PWD/build/generic"
native/check_python.sh "$PWD/build/stock" "$PWD/build/generic"
PYTHONPATH="$PWD/build/generic" "$sdk" exec python3 -c 'import ember; print(ember._ext.__file__)'
```

Prefix the trainer in the earlier example with the same `PYTHONPATH` and
SDK launcher. Use the same absolute `--spark-lib` path at runtime. The check
verifies the imported extension and collector, rejects exchanging the two
targets, and checks that forcing the generated backend rejects the generic
build. Each build requires a fresh directory. An incomplete target retains
`.spark-incomplete` until the linker dependency is verified. Rebuild after
changing the compiler, backend, package sources or collector.
