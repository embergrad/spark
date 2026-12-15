#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
cuda=${CUDA_HOME:-/usr/local/cuda}
"${CXX:-g++}" -std=c++17 -Wall -Wextra -O2 -fPIC -shared spark.cpp -o libspark.so \
    -I"$cuda/include" -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -Wl,-z,defs -lcupti -pthread
