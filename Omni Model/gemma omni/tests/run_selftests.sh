#!/usr/bin/env bash
# Every check that runs without a GPU, a model download, or a network call.
# If this passes, the plumbing is sound; it says nothing about model quality.
set -u
cd "$(dirname "$0")/.."
PY=../../.venv/bin/python
fail=0
run() {
    printf '%-34s ' "$1"
    if out=$("${@:2}" 2>&1); then
        echo "PASS  ${out##*$'\n'}"
    else
        echo "FAIL"; echo "$out" | tail -5; fail=1
    fi
}
run "causal adapter + heads"   $PY core/streaming_adapter.py --selftest
run "node registry guardrails" $PY core/node_registry.py --selftest
run "node manifests + hashes"  $PY core/node_registry.py --all --verify
run "compile all modules"      $PY -m py_compile core/*.py training/*.py \
                                   eval/*.py research/*.py native_runtime/*.py
echo
if [ $fail -eq 0 ]; then echo "ALL SELFTESTS PASS"; else echo "SELFTESTS FAILED"; fi
exit $fail
