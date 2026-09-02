#!/usr/bin/env bash
# Run the production voice apps' selftests — fast, no models, no microphone.
# The old monolith test suites live in _archive/tests/ with the monoliths.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$HERE/../.venv/bin/python"
fail=0
for app in 01_voice_halfduplex.py 02_voice_halfduplex_structured.py \
           03_voice_quasi_fullduplex_structured.py 04_voice_fullduplex_structured.py; do
    printf '\n\033[1m── %s\033[0m\n' "$app"
    "$PY" "$HERE/$app" --selftest | tail -1 || fail=1
done
cat <<'NOTE'

Not covered — these need a human and a microphone:
  * barge-in feel and latency (03, 04)
  * real acoustic echo cancellation (speakers + mic)
  * echo residue not committing during playback (04)
NOTE
[ "$fail" -eq 0 ]
