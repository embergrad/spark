#!/usr/bin/env bash
# Diagnostic only. Use fresh run directories and the isolated Python package.
set -euo pipefail
cd "$(dirname "$0")/.."
ember=${EMBER_ROOT:?Set EMBER_ROOT to an absolute Ember checkout path}
target=${1:?Supply the target created by native/build_python.sh}
root=${2:?Supply the Open Images data root}
[[ -f "$target/ember/_ext.so" ]]
mkdir -p "$root/runs"
for mode in eager graph; do
    run="$root/runs/oi-small-trace-$mode"
    mkdir "$run"
    python3 telemetry/sample.py --interval 0.05 --count 0 > "$run/gpu.jsonl" &
    sampler=$!
    trap 'kill "$sampler" 2>/dev/null || true; wait "$sampler" || true' EXIT
    PYTHONPATH="$target" python3 "$ember/experiments/openimages/train.py" \
        --root "$root" --batch-size 4 --limit 12 --epochs 1 --size 64 --mode "$mode" \
        --trace-start 2 --trace-steps 2 --spark-lib "$PWD/native/libspark.so" --run-dir "$run"
    python3 native/validate.py "$run/trace.jsonl" --first-step 2 --steps 2
    kill "$sampler"
    wait "$sampler" || [[ $? == 143 ]]
    trap - EXIT
    test -s "$run/gpu.jsonl"
done
