#!/usr/bin/env bash
# Run after native/build.sh with the instrumented Ember source on disk.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
ember=${EMBER_ROOT:-/mnt/c/dev/mojo-torch}
lib="$root/native/libspark.so"
src="$root/examples/auto.mojo"
off="$root/build/auto-off"
on="$root/build/auto"
export SPARK_TRACE=${SPARK_TRACE:-"$root/build/auto.jsonl"}
unset SPARK_NAMES
mkdir -p "$root/build" "$(dirname -- "$SPARK_TRACE")"

mojo build -I "$ember" "$src" -o "$off"
readelf -d "$off" > "$off.linkage"
nm -D --undefined-only "$off" >> "$off.linkage"
if grep -Ei 'libspark|cupti|spark_' "$off.linkage"; then
    echo "Unexpected profiling dependency in default executable" >&2
    exit 1
fi
"$off" control

export LD_LIBRARY_PATH="$root/native:${CUDA_HOME:-/usr/local/cuda}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mojo build -I "$ember" -D EMBER_SPARK=1 "$src" -Xlinker "$lib" -o "$on"
readelf -d "$on" > "$on.linkage"
nm -D --undefined-only "$on" >> "$on.linkage"
grep -q libspark.so "$on.linkage"
for name in push pop step_push step_pop start stop; do
    grep -q " U spark_$name$" "$on.linkage"
done

"$on" control
"$on" trace
python3 "$root/native/validate.py" "$SPARK_TRACE" --training-steps 4
python3 "$root/native/report.py" "$SPARK_TRACE" --step 1
