#!/usr/bin/env bash
# Build an isolated, opt-in Python package from an instrumented Ember checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
ember=${EMBER_ROOT:?Set EMBER_ROOT to an absolute Ember checkout path}
target=${1:?Supply a new absolute output directory}
[[ "$target" == /* && "$ember" == /* && -f "$ember/ember/_spark.mojo" ]]
if [[ -f "$ember/python/ember_backend.py" && -n "${MODULAR_MOJO_MAX_DRIVER_PATH:-}" ]]; then
    echo "Build this instrumented Ember package outside the Mojo SDK." >&2
    exit 1
fi
mkdir -- "$target"
native/build.sh
python3 - "$ember" "$target" <<'PY'
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

source, target = map(Path, sys.argv[1:])
for root in (source, source / "python"):
    shutil.copytree(root / "ember", target / "ember", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__*cache__", "*.so", "*.pyc"))
# Recent Ember wheels include a top-level compiler selector. A custom SDK
# would put its own uninstrumented extension ahead of this package's _ext.so.
selector = source / "python/ember_backend.py"
if selector.is_file():
    shutil.copy2(selector, target)
    shutil.copy2(source / "scripts/map_generic.mojo.in", target / "ember")
# Keep importlib.metadata from reporting an unrelated installed Ember version.
project = tomllib.loads((source / "pyproject.toml").read_text())["project"]
name, version = project["name"], project["version"]
revision = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
if subprocess.check_output(["git", "-C", source, "status", "--porcelain", "--", "ember", "python/ember",
                            "python/ember_backend.py", "scripts/map_generic.mojo.in"]):
    revision += "-dirty"
info = target / f"{name.replace('-', '_')}-{version}.dist-info"
info.mkdir()
(info / "METADATA").write_text(
    f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\nX-Ember-Revision: {revision}\n"
)
PY
mojo build "$target/ember/_ext.mojo" --emit shared-lib -D EMBER_SPARK=1 \
    -Xlinker "$PWD/native/libspark.so" -o "$target/ember/_ext.so"
readelf -d "$target/ember/_ext.so" | grep -F "$PWD/native/libspark.so"
