#!/usr/bin/env bash
# Run every automated test under production/.
#
#   ./run_tests.sh          fast — no models loaded, ~5 seconds
#   ./run_tests.sh --omni   also boots llama-omni-server and does a real
#                           speech-to-speech round trip (~1 min, loads 12GB)
#
# None of these need a microphone. What they cannot cover is listed at the end.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$HERE/../.venv/bin/python"
WITH_OMNI=0
[ "${1:-}" = "--omni" ] && WITH_OMNI=1

pass=0; fail=0; skip=0
run() {  # run <name> <dir> <script>
    printf '\n\033[1m── %s\033[0m\n' "$1"
    if (cd "$2" && "$PY" "$3" 2>&1 | grep -viE '^warning|futurewarning|userwarning|weightnorm|super\(\)'); then
        pass=$((pass+1))
    else
        fail=$((fail+1)); printf '\033[31mFAILED: %s\033[0m\n' "$1"
    fi
}

SERVER_PID=""
cleanup() { [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null; }
trap cleanup EXIT

if [ "$WITH_OMNI" = 1 ]; then
    LLM="$HOME/models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q8_0.gguf"
    OMNI="$HOME/GITHUB/llama.cpp-omni"
    if [ -f "$LLM" ] && [ -x "$OMNI/build/bin/llama-omni-server" ]; then
        echo "starting llama-omni-server (12GB, ~10s)…"
        # -c is mandatory: at n_ctx=0 the server accepts audio and silently
        # generates nothing at all.
        ( cd "$OMNI" && ./build/bin/llama-omni-server -m "$LLM" --port 8081 -c 4096 \
            >/tmp/omni-test-server.log 2>&1 ) &
        SERVER_PID=$!
        curl -s --retry 40 --retry-delay 1 --retry-all-errors --max-time 90 \
            http://127.0.0.1:8081/health >/dev/null || echo "server did not come up"
    else
        echo "--omni requested but model or server binary missing; skipping"
        skip=$((skip+1))
    fi
fi

run "voice_gate — wake matching and transcript categorisation"  "$HERE/tests" test_voice_gate.py
run "companion — Silero, routing, endpointing, closure"          "$HERE/tests" test_companion.py
run "companion vs measured baseline — behavioral comparison"    "$HERE/tests" compare_companion_original.py
run "omni client — chunking, playback termination, round trip"   "$HERE/tests" test_voice_omni.py
run "ab_test — latency maths, attribution, backend interface"    "$HERE/tests" test_ab_test.py
run "streaming — cancellation, chunker, backpressure, barge-in"  "$HERE/tests" test_streaming.py

printf '\n\033[1m════ %d suites passed, %d failed, %d skipped\033[0m\n' "$pass" "$fail" "$skip"

cat <<'NOTE'

Not covered by any of the above — these need a human and a microphone:
  * real conversational latency        ab_test/run.sh --blind
  * barge-in / interruption latency    scenarios 2, 6, 7
  * whether MiniCPM duplex ever SPEAKs run.sh --backend B --duplex
  * real acoustic echo cancellation    full-duplex apps, speakers + microphone
NOTE

[ "$fail" -eq 0 ]
