# Compare synchronized training steps

Run from the Spark checkout in Bash. The analysis uses only Python's standard
library. The example uses local experiment artifacts, which are outside Git.

```bash
d=~/dev/data/openimages/runs
python3 native/compare_traces.py "$d"/profile-{ember,torch}-trace-v2 \
  --controls "$d"/profile-{ember,torch}-control-v2
python3 native/compare_traces.py "$d"/profile-{torch,torch-cl}-trace-v2 \
  --controls "$d"/profile-{torch,torch-cl}-control-v2
python3 native/compare_traces.py "$d"/profile-{torch-cl,torch-packed}-trace-v2 \
  --controls "$d"/profile-{torch-cl,torch-packed}-control-v2
python3 -m unittest discover -s native
```

Pass two run directories or two trace files. Use `--top 10` for more symbols
or `--json` for untruncated names, per-step counts and timings in ns, graph
groups and family means and medians. A missing family contributes zero on
that step. Unrecognized symbols appear in `unmatched`. Inspect raw symbols
when changing software versions or workloads.

Each trace requires one GPU and the same consecutive, positive step IDs,
with no failed or dropped records. The optional sibling `steps.jsonl` adds
host timings and checks the CUPTI start/end bounds when present. For OI-20,
`config.json` checks the window, batch size, precision, seed, epoch, learning
rate, image size and hashes of the manifest, initialization and sample order.
Controls additionally check each backend's version, mode, recorded layout,
warm weights and predictions over the shared prefix. Without configuration
files, verify workload and input identity separately.

## Compare compiler builds

For standalone traces such as [the alternating training example](README.md#compare-stock-mojo-builds),
validate each capture first, then require a symbol check before comparing:

```sh
python3 native/compare_traces.py "$TRACE_120" "$TRACE_130" --cross-compiler --json
```

The check also runs automatically when both sibling `metrics.jsonl` files
have v2 headers with different compiler names, versions or binary hashes.
It compares call counts by implementation family, operation and direct vs
graph execution within each step. Graph and node IDs belong to one process.
The JSON keeps the full symbol and its family for each build. A changed
compiler suffix can still map to the same family. This does not establish a
one-to-one correspondence between specializations within that family.

An unknown symbol or changed distribution stops the comparison. Inspect the
raw traces and the implementation before extending `family()` and its tests.
Do not pair kernels by launch order or infer individual operations from a
replay label. Use untraced measurements for speed comparisons.

## OI-20 diagnostic on one RTX 5060 Ti

Ember 0.4.6 graph and PyTorch 2.15.0+cu132 reduce-overhead, BF16,
128 images per batch at 128 × 128, seed 42, WSL2. Each process warmed
48 steps. CUPTI measured steps 49–80. Separate untraced controls ran
steps 49–304. These short single runs inform kernel investigations.
They do not measure convergence, startup, validation, or whole-epoch speed.

Mean ms per step, excluding data loading from the synchronized call.
The links open the local Spark dashboard if serving the runs above.

| Run | Control load | Control call | Traced call | Kernel union | Internal gaps | Outside span | Graph kernels + direct |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Ember](http://127.0.0.1:8765/?run=profile-ember-trace-v2&tab=kernels) | 1.240 | 8.019 | 7.937 | 6.128 | 0.015 | 1.794 | 82 + 0 |
| [Torch](http://127.0.0.1:8765/?run=profile-torch-trace-v2&tab=kernels) | 1.599 | 11.724 | 11.736 | 9.493 | 0.132 | 2.112 | 31 + 56 + 3 |
| [Torch channels last](http://127.0.0.1:8765/?run=profile-torch-cl-trace-v2&tab=kernels) | 1.760 | 10.070 | 10.547 | 7.715 | 0.487 | 2.346 | 25 + 43 + 4 |
| [Torch host packed](http://127.0.0.1:8765/?run=profile-torch-packed-trace-v2&tab=kernels) | 5.967 | 10.294 | 10.077 | 7.660 | 0.124 | 2.292 | 25 + 43 + 3 |

The **3.799 ms** mean traced call gap between default Torch and Ember
comprises 3.365 ms of additional kernel coverage, 0.117 ms of gaps between
kernels, and 0.317 ms outside the first-to-last kernel span. Coverage merges
overlapping intervals across streams. Kernel sums exceed coverage by
0.004 ms on Ember and 0.009 ms on default Torch. The residual includes
unmeasured activity such as transfers, synchronization and host work. It
cannot establish CPU time or GPU idleness. Use untraced controls for wall
time comparisons, as profiling can perturb scheduling.

Ember replayed one graph per step. Torch replayed two, with direct kernels
including a fill, multi-tensor update and conversion. Graph launches use
distinct graph and correlation ID pairs. They differ from compile graph
counts. All kernels were assigned to steps, including Torch autograd worker
replays. Torch lacks per-operation labels here.

### What changes with layout

Mean summed ms per step for selected symbol families, including overlap.

| Family | Ember | Torch | Channels last | Host packed |
|---|---:|---:|---:|---:|
| NCHW → NHWC | 0 | 1.750 | 0 | 0 |
| NHWC → NCHW | 0 | 0.317 | 0 | 0 |
| NHWC padding | 0 | 0 | 0.245 | 0.232 |
| Direct copy | 0 | 0 | 0.108 | 0 |
| Convolution | 2.205 | 2.958 | 2.374 | 2.387 |
| Pooling including fused kernels | 1.160 | 3.192 | 3.731 | 3.750 |
| Fused convolution helpers | 0 | 0.921 | 0.902 | 0.918 |
| Elementwise | 1.505 | 0.001 | 0.001 | 0.001 |
| GEMM and tensor core helpers | 0.981 | 0.134 | 0.135 | 0.145 |

Channels-last device tensors removed all 14 forward layout conversions and
seven reverse conversions per step. Two NHWC padding kernels and a direct
copy appeared. Convolution fell by 0.584 ms while pooling-labelled work rose
by 0.539 ms. The 256-step control call improved by 1.654 ms, less than the
2.068 ms of explicit conversions. Packing on the host removed the direct
copy but added 4.207 ms to control loading versus device-only channels last.

Only explicit cuDNN conversion symbols count as layout conversions. cuDNN
CUTLASS implicit GEMM kernels count as convolution. Triton symbols containing
max pooling may also perform ReLU, threshold backward, or casts. Those fused
symbols count once under pooling, so comparisons of isolated mathematical
operations would be misleading. On Ember, the largest single weight-gradient
symbol averaged 1.295 ms and one GEMM symbol averaged 0.922 ms. Both deserve
shape-specific investigation before drawing optimization conclusions.
