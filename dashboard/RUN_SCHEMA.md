# Spark run format v2

Create a new directory per attempt, including retries. Use `<label>-<uuid4>`
or `group/<label>-<uuid4>` and set `run_id` to the exact relative POSIX path.
Create it exclusively. Never rename, append a second attempt or write logs
to the group itself. A resumed run adds `resumed_from`, `epoch` and `step`.

Write `metrics.jsonl` as UTF-8, one object per line, finite numbers only.
Every event has `kind` and an RFC 3339 UTC `timestamp`. Flush the header
before risky work. Keep unknown readings null, including seed if unknown.
An example with synthetic IDs and measurements:

```jsonl
{"kind":"run","schema":2,"timestamp":"2026-12-18T12:00:00Z","run_id":"study/adam-700a3253-c785-493a-a141-45790266ca28","role":"candidate","repos":{"nico-byte/spark":{"commit":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","dirty":false},"example/workload":{"commit":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","dirty":false}},"framework":{"name":"pytorch","version":"2.15.0+cu132","mode":"compiled","backend":"inductor","compile_mode":"reduce-overhead"},"compiler":null,"hardware":{"os":"Linux 6.18 WSL2","driver":"621.40","cuda_runtime":"13.2","cuda_toolkit":"13.3","gpus":[{"index":0,"uuid":"GPU-example","name":"Example GPU","vram_mib":16384}]},"config":{"model":"Adam","precision":"fp32","shape":[65536],"warmup":16,"synchronization":"before and after loop"},"dataset":null,"seed":0}
{"kind":"point","timestamp":"2026-12-18T12:00:04Z","case":"adam-fp32","phase":"steady","step":17,"repetition":1,"iterations":512,"pair":3,"position":1,"elapsed_ns":4200000}
{"kind":"end","timestamp":"2026-12-18T12:00:05Z","status":"completed","elapsed_s":5.0,"step":17,"exit_code":0}
```

- Use `experiment`, `baseline`, `candidate` or `control`. Record each involved
  `owner/repo` at the actual build or execution revision: full commit ID and
  dirty boolean, including Spark, workload, Ember and any source-built fork.
  Keep executable or extension `binary_sha256` separate from Git IDs.
  When the harness and measured library share a repo, `repos` identifies the
  measured build. Use `config.workload_source` for the harness's `repo`,
  `path`, `commit` and `dirty`. A same-build repeat uses `role: "baseline"`
  and `config.arm: "repeat"`. Reserve `control` for untraced imports.
- Record the loaded framework version. Ember uses `name: "ember"` with
  `eager`, `graph` or `mojo-graph` in separate runs. `mojo-graph` is a compiled
  Mojo program that replays its captured step without Python. PyTorch uses `pytorch` with `eager`, `cuda-graph` or
  `compiled`. Compiled runs include `backend` and exact `compile_mode`.
  Append `+cl` for channels-last tensors and `+cudnn` for the cuDNN
  algorithm search to a PyTorch mode, in that order.
- For Mojo use `compiler` with `name`, `version`, `version_output`,
  `binary_sha256` and `verified`. Run the actual compiler with `--version`
  under the build launcher, hash the resolved binary and bind this evidence
  to the artifact. Record each arm separately: stock Mojo `1.2.0` with
  MAX `26.7.0`, stock `1.3.0` with MAX `26.8.0`, or the exact SDK version
  (for example `1.2.0+ember.5`). For a plain stock banner, match the driver
  hash to the corresponding `mojo-compiler` wheel's `RECORD` digest. An SDK
  needs explicit binary identification or a verified release digest. Keep
  `path` and `evidence` when available. A package pin is insufficient. If
  ambiguous set `version: null, verified: false`.
  Use `compiler: null` when no separate compiler applies. Spark checks the
  supplied evidence fields; it does not run a compiler on the viewing host.
  Different compiler versions can supply training baselines for the same
  workload. A profiling overhead control must use the same compiler and build.
- In `hardware`, prefer `os: {name, kernel, wsl}` with a boolean `wsl`.
  A single OS string also works. Include `driver`, `cuda_runtime` and
  `cuda_toolkit` as version strings or null, plus optional `cpu`. For Mojo
  programs using the CUDA driver API alone, `cuda_runtime` is null and
  `cuda_toolkit` records the collector's build toolkit. Each GPU in `gpus`
  has `index`, `uuid`, `name` and `vram_mib`. Use `gpus: []` for CPU.
- For datasets supply `name`, `manifest_sha256` and
  `split_counts`. Put workload settings, batch size, schedule, input identity,
  trace window, sampling and power settings in `config` where applicable.
  Settings known only after the header can follow in one `config` event;
  Spark adds them to the header's `config`, which wins on conflict.
- Stream `metric` events with applicable `epoch`, `step`, `split` (`train`,
  `val` or `validation`, `test`), `lr`, `loss`, `accuracy`, `map50`, other quality metrics,
  `samples`, `elapsed_s` and `samples_per_s`. Use fractions for accuracy and
  AP. Keep `inference_s` separate. Continue writing device samples to
  `gpu.jsonl`, kernel records to `trace.jsonl` and diagnostics separately.
- Spark also reads the first OI-20 benchmark headers, which record split counts
  without `manifest_sha256`, a compiler package version without evidence and
  modes such as `reduce-overhead+cl`. It shows the manifest as unknown and the
  compiler as unverified. New producers should write the fields above.
  In other runs, missing compiler evidence or dataset fields give a warning
  above the charts. Any other problem shows raw events instead of charts.
- The launcher writes one final `end` with `completed`, `failed` or
  `interrupted`, total `elapsed_s`, last progress and any `exit_code`,
  `signal` and `reason`. A missing end is never success for v2.

## Attach a control after measurement

Keep logging outside the timed loop. Supply the original run header with
`traced: false`, raw points and end in a separate JSONL stream. The Linux
importer generates `run_id`, `role: "control"`, `control_for` and
`source_sha256` from the target ID and raw input. It prints the new directory
ID, or the existing ID for an identical source and target.

```sh
python3 dashboard/import_control.py timings.jsonl --runs "$ROOT" --control-for "$TARGET_ID"
python3 dashboard/import_control.py steps.jsonl --metadata metadata.jsonl --runs "$ROOT" --control-for "$TARGET_ID"
```

The second form takes a separate two-line `run`, `end` envelope. Supply
the actual measurement configuration and outcome. Bare native `step`,
`call_ns`, `load_ns` records represent measured steps after warmup; defaults
are case `step`, phase `steady`, repetition 1. Missing timestamps use the
recorded end boundary with `timestamp_basis: "window_end"`. Do not invent
missing provenance or infer trace state from filenames.

For comparisons record `config.warmup` and `config.synchronization`. Use
matching inputs, build, device, seed, mode and workload settings. Record
each timed `point` with case, phase, step, repetition and unit-suffixed measures.
Correctness points (`phase: "check"`) can omit repetition and iterations.
They remain in Metrics with `checked_values` and `max_abs_error`. A trace's
`device_sum_ns` sums kernel durations and cannot stand in for wall time.
Only `steady` windows with the same case, scope (`elapsed_ns` or `call_ns`),
step, repetition, iterations and pair are compared. `position` records order.
Keep `load_ns` separate. The Controls tab shows medians and median paired
overhead, with links to individual windows. Unmatched, duplicate, failed,
interrupted and unverifiable runs remain visible outside paired results.
