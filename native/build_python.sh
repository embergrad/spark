#!/usr/bin/env bash
# Build an isolated, opt-in Python package from an instrumented Ember checkout.
set -euo pipefail
cd -P "$(dirname "$0")/.."
ember=${EMBER_ROOT:?Set EMBER_ROOT to an absolute Ember checkout path}
target=${1:?Supply a new absolute output directory}
[[ "$target" == /* && "$ember" == /* && -f "$ember/ember/_spark.mojo" ]]
mkdir -- "$target"
mkdir "$target/ember"
# Prevent fallback to a site-packages install even if the collector build fails
# before copying Ember's own import-time guard.
echo 'raise ImportError("Incomplete Spark build")' > "$target/ember/__init__.py"
touch "$target/ember/.spark-incomplete"
native/build.sh
lib="$PWD/native/libspark.so"
python3 - "$ember" "$target" "$lib" <<'PY'
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

source, target, library = map(Path, sys.argv[1:])
for root in (source, source / "python"):
    shutil.copytree(root / "ember", target / "ember", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__*cache__", "*.so", "*.pyc"))
# Merge the same compiler selector and template as the Python wheel.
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

# Import the selector from the merged target, never from site-packages.
if selector.is_file():
    sys.path.insert(0, str(target))
    import ember_backend
    if hasattr(ember_backend, "build_instrumented"):
        ember_backend.build_instrumented(library)
        sys.exit(0)

# Earlier revisions can only build stock extensions.
if os.environ.get("MODULAR_MOJO_MAX_DRIVER_PATH") or os.getenv("EMBER_MAP_BACKEND", "auto") != "auto":
    sys.exit("This Ember checkout lacks instrumented SDK support. Use stock Mojo without an override.")
subprocess.run(["mojo", "build", target / "ember/_ext.mojo", "--emit", "shared-lib",
                "-D", "EMBER_SPARK=1", "-Xlinker", library, "-o", target / "ember/_ext.so"],
               check=True)
PY
readelf -dW "$target/ember/_ext.so" | grep -F "[$lib]"
rm -- "$target/ember/.spark-incomplete"
