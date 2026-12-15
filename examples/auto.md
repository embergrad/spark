# Automatic Ember operation labels

Use [Ember revision 48ca627](https://github.com/nico-byte/ember/commit/48ca6273e2cfdbe869fadcfa917cfd8955985f2d)
to reproduce this example. It includes `ember/_spark.mojo` and the instrumented
operations required for automatic labels. Stock Ember v0.4.6 lacks these hooks.
Use the [native example prerequisites](README.md) plus GNU binutils for
`readelf` and `nm`.

```sh
export EMBER_ROOT=/path/to/instrumented/ember
native/build.sh
examples/auto.sh
python3 native/report.py build/auto.jsonl --step 2
```

By default the trace goes to `build/auto.jsonl`. Set `SPARK_TRACE` to choose
another destination. The script unsets `SPARK_NAMES` to use the collector's
operation IDs. It runs one control with the default build and a second control
and trace with the same opt-in executable. Each process warms up one training
step and one graph replay, zeros the parameters and synchronizes before
starting collection. Both controls skip collector startup.

## Where the labels come from

`auto.mojo` chooses the trace window and explicitly wraps each step in
`spark_step_push` and `spark_step_pop`. Step numbers start at 1. Ember supplies
the nested operation ranges internally. The application supplies no operation
names or operation IDs.

| ID | Ember entry point | Collector label |
| --- | --- | --- |
| 1 | GPU path of `matmul_into` | `matmul_into` |
| 2 | In-place `relu_` in ember.ops | `relu_` |
| 3 | `StepGraph.replay` | `graph_replay` |
| 5 | Both `Tape.backward` overloads | `backward` |
| 6 | GPU path of `ember.autograd.mse` | `mse` |
| 7 | `SGD.step` | `sgd` |

This is partial coverage. Other eager operations may have only a step ID.
Backward is one scope. Capture happens before tracing, and a replay supplies
one operation label across its graph nodes. The trace preserves graph and
node identifiers without guessing their source operations.

## Build and verification

From the repository root, the default build needs only Ember and Mojo.

```sh
mkdir -p build
mojo build -I "$EMBER_ROOT" examples/auto.mojo -o build/auto-off
build/auto-off control
```

The opt-in build requires the Spark library and a compile-time definition.

```sh
mojo build -I "$EMBER_ROOT" -D EMBER_SPARK=1 examples/auto.mojo \
    -Xlinker "$PWD/native/libspark.so" -o build/auto
build/auto control
SPARK_TRACE="$PWD/build/auto.jsonl" build/auto trace
python3 native/validate.py build/auto.jsonl --training-steps 4
```

The default build resolves the inline range helpers to empty bodies at
compile time. The script checks the executable's dynamic dependencies and
undefined symbols for Spark and CUPTI, then requires all six Spark symbols
in the opt-in binary. Timing equivalence would require a separate measurement.

## Training check

A fixed projection and in-place ReLU produce a 16 × 16 target of alternating
ones and zeros. The trainable FP32 tensor starts at zero. Mean squared error
and SGD with learning rate 64 halve the distance to the target on every
update because `2 × 64 / 256 = 0.5`. Steps 1 and 3 run eagerly. Steps 2 and
4 replay the captured training step. All three runs check all 256 final values
against alternating 0.9375 and 0.

On an RTX 5060 Ti under WSL2 with Mojo 1.2.0, all 42 kernels had both
operation and step IDs, with no dropped records. Each eager step had 10
kernels, including five for MSE and two for backward. Each replay had 11
nodes, including a `memcpy32_post` kernel. Counts may differ by device or
runtime. The validator checks the eager labels and repeated graph identities.
