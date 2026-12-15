#!/usr/bin/env bash
# Build native/build.sh first. Run with Mojo on PATH.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
export SPARK_TRACE="$PWD/build/fused.jsonl"
export SPARK_NAMES=4=square_plus_one
export LD_LIBRARY_PATH="$PWD/native${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mojo build -I "${EMBER_ROOT:-/mnt/c/dev/mojo-torch}" examples/fused.mojo \
    -Xlinker "$PWD/native/libspark.so" -o build/fused
build/fused
python3 - "$SPARK_TRACE" <<'PY'
import json
import sys

with open(sys.argv[1]) as trace:
    kernel, summary = map(json.loads, trace)
if (kernel["kind"], kernel["external_id"], kernel["operation"]) != ("kernel", 4, "square_plus_one"):
    raise SystemExit("Incorrect fused operation attribution")
if (summary["kind"], summary["kernels"], summary["correlated"], summary["dropped"], summary["failed"]) != ("summary", 1, 1, 0, False):
    raise SystemExit("Unexpected trace summary")
print("Verified 4096 elements and one correlated square_plus_one kernel")
PY
