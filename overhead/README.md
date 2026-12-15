# Monitor and trace overhead

Use the Spark-enabled Ember checkout described in [automatic hooks](../examples/auto.md).
On WSL or Linux, put Mojo on PATH and run from the Spark repository root.

```sh
native/build.sh
EMBER_ROOT=/path/to/ember overhead/build.sh
python3 overhead/run.py
python3 overhead/run.py --summary
```

The runner replaces local pair logs in `build/overhead/`. The summary command
reads those files without using the GPU. Each trace process buffers a fixed
5,500 steps and exits after flushing. Only the last trace is kept.

## Protocol

- Each step runs a deterministic FP32 512 × 512 matrix multiplication and
  in-place ReLU directly, then replays a graph with both operations. Every
  process warms up 5,000 steps, clears outputs, synchronizes, measures through
  the final synchronization and checks all elements of both outputs.
- Both comparisons use the same executable with Ember operation hooks compiled
  in. Control leaves the collector inactive. This measures incremental overhead
  with hooks available. It cannot quantify the cost of compiling in the hooks.
- Discard one full control before each series. Run ten fresh process pairs per
  mode, starting with control on odd pairs and instrumentation on even pairs.
- Monitor uses 34,000 steps with the standalone sampler targeting 250 ms
  between rounds. Setup includes the first complete reading before workload
  launch. Shutdown measures sampler termination. Count query completions on
  the first GPU within the warm loop using the host UTC to monotonic offset,
  rejecting clock drift above 1 ms. The timestamps reflect driver query
  completion and may differ from actual hardware sampling times.
- Trace uses 5,500 steps with automatic operation labels and explicit step IDs.
  Validate all four kernels per step, node IDs, correlation and loss counts.
  Report collector startup and stop (flush and file output) separately.
- Calculate each pair's percent change as `100 × (active / control − 1)`.
  Resample ten pairs with replacement 10,000 times (seed 42). Report the
  2.5th and 97.5th percentiles of the resampled medians.

## Local observations

Ubuntu 26.04 on WSL2, RTX 5060 Ti, 180 W limit, driver 621.40, CUDA 13.3,
Mojo 1.2.0 and Ember `ccda327` with local Spark hooks. Tested SHA-256 prefixes
were `d56d4f763c2d` for the workload executable and `7e343843c443` for the
collector library.

| Mode | Median change | Range | 95% bootstrap interval | Median setup | Median stop |
| --- | ---: | --- | --- | ---: | ---: |
| Monitor | +0.183% | −17.181% to +10.438% | −11.587% to +6.914% | 92.27 ms | 0.96 ms |
| Trace | −3.425% | −12.883% to +2.208% | −9.977% to +0.003% | 10.89 ms | 19.19 ms |

Including setup and stop, the **trace session** median change was **+5.955%**
(range −4.277% to +11.898%, 95% bootstrap interval −1.497% to +9.085%).
This applies the same paired calculation to setup + loop + stop on each side.
It includes the trace write and excludes process startup, warmup and validation.

All outputs passed verification. Monitor recorded 81 samples inside timed
windows. The 71 gaps between successive completions within those windows
ranged from **45.69 to 776.51 ms** (median 251.74 ms). Treat the requested
250 ms interval as a target. Use actual timestamps when interpreting samples.

All 220,000 traced kernels had step and operation assignments with
zero reported drops. All three intervals include zero. The monitor interval extends
above the 1% target. These short runs establish neither a speedup nor a
sub-1% bound. Scheduling, GPU clock changes and run order may affect these
results. A dedicated host and longer windows would improve precision.

### Paired loop durations in nanoseconds

The two control columns belong to separate experiments. Samples count only
the monitor window.

| Pair | Monitor control | Monitor | Samples | Trace control | Trace |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2441802313 | 2022281319 | 9 | 334442437 | 329950897 |
| 2 | 2129314937 | 2107548246 | 8 | 360140732 | 315590491 |
| 3 | 2114915812 | 2335661175 | 9 | 357321677 | 321670878 |
| 4 | 2248310360 | 2320418630 | 9 | 377916820 | 359520629 |
| 5 | 2185802546 | 2336932143 | 9 | 359052678 | 356248451 |
| 6 | 2072870348 | 2258464927 | 8 | 338318711 | 342884358 |
| 7 | 2237843654 | 2156059236 | 8 | 315939526 | 322915400 |
| 8 | 2243563971 | 1983604666 | 6 | 331581442 | 323372336 |
| 9 | 2322209891 | 2031512378 | 8 | 330483190 | 316027219 |
| 10 | 2279763718 | 2311431561 | 7 | 359884149 | 313520414 |

### Paired session durations in nanoseconds

| Pair | Control session | Trace session |
| ---: | ---: | ---: |
| 1 | 334442577 | 359252495 |
| 2 | 360140912 | 348255005 |
| 3 | 357321767 | 351971542 |
| 4 | 377916950 | 383586262 |
| 5 | 359052778 | 383901858 |
| 6 | 338318831 | 375388918 |
| 7 | 315939636 | 353530197 |
| 8 | 331581552 | 355496719 |
| 9 | 330483340 | 346970078 |
| 10 | 359884259 | 344493470 |
