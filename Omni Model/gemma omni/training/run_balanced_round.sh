#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
PY=../../.venv/bin/python
export JAEGER_GPU_WINDOW=YES
echo "=== train on the error-balanced mix (meeting 40%, read floored at 10%) ==="
$PY -u training/context_train.py ce --split domainmix_balanced --steps 10000 \
    --resume checkpoints/KEYPOINT_stream_bargein_3.136pct.npz \
    --save adapter_balanced.npz --log-every 500
echo "=== re-benchmark: did the SPREAD tighten? ==="
$PY -u eval/benchmark_suite.py --label balanced-round1-20260826 \
    --adapter checkpoints/adapter_balanced.npz
echo "=== balanced round complete ==="
