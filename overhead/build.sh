#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
native/ember_build.sh -D EMBER_SPARK=1 \
    overhead/workload.mojo -Xlinker "$PWD/native/libspark.so" -o build/workload
