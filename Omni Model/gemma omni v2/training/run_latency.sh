#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
PY=../../.venv/bin/python
echo "=== A: self-voice A/B (does knowing its own voice cut false barge-ins?) ==="
$PY -u eval/eval_bargein.py --split bargein_train
echo
echo "=== B: latency, production front end ==="
$PY -u eval/latency_bench.py --clips 24 --mode both
echo "=== latency stage complete ==="
