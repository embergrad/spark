#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
mojo build -I "${EMBER_ROOT:-/mnt/c/dev/mojo-torch}" -D EMBER_SPARK=1 \
    overhead/workload.mojo -Xlinker "$PWD/native/libspark.so" -o build/workload
