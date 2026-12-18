#!/usr/bin/env bash
# Run from any directory after building native/libspark.so.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
ember=${EMBER_ROOT:-/mnt/c/dev/mojo-torch}
count=${ITERATIONS:-50}
lib="$root/native/libspark.so"
if [[ ! -f "$lib" || ! -f "$ember/ember/__init__.mojo" ]]; then
    echo "Build $lib and point EMBER_ROOT to the Ember checkout." >&2
    exit 1
fi
export SPARK_TRACE=${SPARK_TRACE:-"$root/build/ember.jsonl"}
export SPARK_NAMES="1=matmul_into,2=relu_,3=graph_replay"
export LD_LIBRARY_PATH="$root/native:${CUDA_HOME:-/usr/local/cuda}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$root/build" "$(dirname -- "$SPARK_TRACE")"
exe="$root/build/ember_gpu"
"$root/native/ember_build.sh" "$root/examples/ember_gpu.mojo" -Xlinker "$lib" -o "$exe"
if [[ -n ${PAIRS:-} ]]; then
    exec python3 "$root/examples/pairs.py" "$exe" "$count" "$PAIRS"
fi
"$exe" control "$count"
"$exe" trace "$count"
test -s "$SPARK_TRACE"
echo "Trace: $SPARK_TRACE"
