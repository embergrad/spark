#!/usr/bin/env bash
# Keep the selected Mojo driver and Ember include directory together.
set -euo pipefail
ember=${EMBER_ROOT:-/mnt/c/dev/mojo-torch}
if [[ -n ${MODULAR_MOJO_MAX_DRIVER_PATH:-} || ${EMBER_MAP_BACKEND:-auto} != auto ]]; then
    if [[ ! -f "$ember/python/ember_build.py" ]]; then
        echo "This Ember checkout lacks the compiler selector. Use stock Mojo without an override." >&2
        exit 1
    fi
    exec python3 "$ember/python/ember_build.py" build "$@"
fi
# Older checkouts and standalone Mojo installs need no Python compiler package.
exec mojo build -I "$ember" "$@"
