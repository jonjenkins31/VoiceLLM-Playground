#!/usr/bin/env bash
# Launch the A/B test. Run from anywhere.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="$HERE/../../.venv/bin/python"
[ -x "$VENV" ] || { echo "venv not found at $VENV" >&2; exit 1; }
[ -f "$HERE/../core/native/libomni_shim.dylib" ] || {
    echo "building omni shim..." >&2; bash "$HERE/../core/native/build.sh"; }
cd "$HERE" && exec "$VENV" app.py "$@"
