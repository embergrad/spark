# Native GPU activity tracing

Spark records individual CUDA kernel executions with CUPTI Activity.
This prototype was tested in WSL2 on a GeForce RTX 5060 Ti using the
CUDA 13.3 toolkit, GCC, stock Mojo 1.2.0 and Python 3. It reads
`CUpti_ActivityKernel12` and needs matching CUPTI headers and library.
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

## Instrument another workload

Link `native/libspark.so` into the Mojo executable with
`-Xlinker "$PWD/native/libspark.so"`. Use the C ABI in [spark.h](spark.h)
via Mojo's `std.ffi.external_call`. Every function returns Int32 and
zero means success. Use a single tracing session per process and a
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
5 for backward, 6 for mse and 7 for sgd. Setting `SPARK_NAMES` replaces
this table. Set `SPARK_NAMES=1=matmul_into,2=relu_,3=graph_replay` to map positive
integer IDs to simple ASCII names without commas. Use `SPARK_TRACE`
to select a writable file. By default the collector overwrites
`spark.jsonl` in the current directory. Use a separate file for each run.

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
