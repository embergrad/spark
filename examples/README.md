# Native Ember examples

Use Linux or WSL with an NVIDIA GPU, CUDA toolkit and CUPTI, a C++17 compiler,
Python 3 and Mojo on PATH. Set `CUDA_HOME` if the toolkit is outside
`/usr/local/cuda`. Run from the Spark checkout with fresh trace destinations.

```sh
export EMBER_ROOT=/path/to/ember
native/build.sh
examples/run_ember.sh
python3 native/validate.py build/ember.jsonl --ember-iterations 50
python3 native/report.py build/ember.jsonl
examples/fused.sh
```

## What the labels mean

Each iteration of `ember_gpu.mojo` computes a 512 × 512 FP32 matrix product
and in-place ReLU directly, then replays a CUDA graph with the same operations.
The input is all ones and the weight columns alternate +1 and −1. Both paths
must produce alternating columns of 512 and 0. The program clears both outputs
after warmup and checks every final element outside the timing window.

The caller supplies IDs 1 (`matmul_into`), 2 (`relu_`) and 3 (`graph_replay`).
On the tested GPU the two direct kernels had separate launch correlation IDs
and zero graph IDs. Each replay had two distinct graph node IDs sharing one
launch correlation ID. The validator checks this pattern and counts. A different
kernel decomposition may require a different expectation. Operation IDs repeat
across iterations and cannot identify a training step by themselves.

The separate `fused.sh` example verifies all 4,096 elements of `x * x + 1`
and checks that `build/fused.jsonl` contains one correlated kernel with
the manual label `square_plus_one` (ID 4). Multiplication and addition share
one measured duration. Spark does not infer a breakdown.

## Paired trace experiment

```sh
PAIRS=10 ITERATIONS=500 SPARK_TRACE=build/short.jsonl examples/run_ember.sh
PAIRS=10 ITERATIONS=5000 SPARK_TRACE=build/long.jsonl examples/run_ember.sh
```

Each command builds one executable. Each pair uses fresh processes, alternating
which mode runs first. The control skips the Spark API calls. Both modes warm
up eager execution and graph replay, synchronize, then time the loop through
its final GPU synchronization. Setup and stop (including flushing and writing
the trace) are timed separately. The runner validates every numbered trace
(e.g. `short-01.jsonl`) and prints raw timings in ns. Keep windows bounded
because the collector buffers records in memory.

### Local observations

Ubuntu 26.04 on WSL2, RTX 5060 Ti, 180 W power limit, driver 621.40, CUDA
13.3, Mojo 1.2.0 (2016d0cd), Ember v0.4.6 (ccda327), pre-commit Spark sources
(SHA-256 prefixes `994398d0e4ca` for spark.cpp and `8e30a15aefbf` for
ember_gpu.mojo). Deterministic inputs, one matrix pair, no telemetry sampler.

| Iterations | Correlated / recorded | Dropped | Median change | Range | 95% bootstrap interval | Median setup | Median stop |
| ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| 500 | 20,000 / 20,000 | 0 | +3.68% | −46.61% to +26.64% | −17.12% to +22.00% | 10.79 ms | 2.78 ms |
| 5,000 | 200,000 / 200,000 | 0 | −3.11% | −13.16% to +21.21% | −7.85% to +8.99% | 10.89 ms | 12.17 ms |

Change is `100 × (trace / control − 1)` per pair. The interval uses the
2.5th and 97.5th percentiles of 10,000 resampled medians (seed 42). Both
intervals span zero. These short runs establish attribution on this setup.
They cannot establish a speedup, a tight overhead bound or monitor-mode cost.

Raw warm-loop elapsed times in ns, with control first on odd pairs.

| Pair | 500 control | 500 trace | 5,000 control | 5,000 trace |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 33722352 | 41140701 | 347277201 | 420927593 |
| 2 | 31531969 | 30706195 | 287952727 | 341475145 |
| 3 | 46901402 | 36829666 | 312538074 | 310653431 |
| 4 | 31601302 | 38748180 | 305806127 | 325746176 |
| 5 | 31813926 | 40289956 | 300403391 | 314612018 |
| 6 | 30521325 | 36390603 | 317057310 | 297383590 |
| 7 | 60849974 | 32490727 | 341073464 | 321938248 |
| 8 | 29581962 | 30528136 | 419077401 | 386442945 |
| 9 | 37560830 | 31128899 | 354872447 | 321172516 |
| 10 | 35249435 | 36713954 | 376136075 | 326619464 |
