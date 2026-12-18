#!/usr/bin/env bash
# Check two complete Spark packages in separate interpreters.
set -euo pipefail
stock=$(realpath "${1:?Supply the stock build directory}")
generic=$(realpath "${2:?Supply the generic SDK build directory}")
sdk=${EMBER_SDK:-ember-sdk}
unset EMBER_MAP_BACKEND PYTHONOPTIMIZE
check() {
    local package=$1 expected=$2
    shift 2
    PYTHONPATH="$package" "$@" python3 -B -P - "$package" "$expected" <<'PY'
import ctypes
import json
from pathlib import Path
import sys

package = Path(sys.argv[1]) / "ember"
expected = sys.argv[2]
stamp = json.loads((package / "_ext.spark.json").read_text())
try:
    import ember
except ImportError as error:
    if expected != "reject" or "Spark build does not match" not in str(error):
        raise
else:
    import ember_backend
    assert expected != "reject", "mismatched Spark build imported"
    assert stamp["generic"] == ember_backend.select().generic == (expected == "generic")
    assert Path(ember._ext.__file__).resolve() == package / "_ext.so"
    def start(library):
        return ctypes.cast(ctypes.CDLL(library).spark_start, ctypes.c_void_p).value
    assert start(ember._ext.__file__) == start(stamp["collector"])
print(package, expected, "OK")
PY
}
check "$stock" stock
check "$generic" generic "$sdk" exec
check "$stock" reject "$sdk" exec
check "$generic" reject
EMBER_MAP_BACKEND=generated check "$generic" reject "$sdk" exec
