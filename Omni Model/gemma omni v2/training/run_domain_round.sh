#!/usr/bin/env bash
# Encode the new AMI, rebuild the domain mix with it, train, re-benchmark.
set -e
cd "$(dirname "$0")/.."
PY=../../.venv/bin/python
export JAEGER_GPU_WINDOW=YES

echo "=== 1/5 encode AMI clean (8.0h spontaneous meeting speech) ==="
$PY -u training/gemmaomni_train.py precompute \
    --manifest "$HOME/models/jaeger-training-data/gemmaomni-cache-v1/ami_clean/manifest.jsonl" \
    --split ami_clean_feat --node stock-whisper-medium-stream-bargein-93h \
    --device mps --max-seconds 20 --limit 20000 --licence CC-BY-4.0

echo "=== 2/5 encode AMI overlap (6.3h REAL multi-party barge-in) ==="
$PY -u training/gemmaomni_train.py precompute \
    --manifest "$HOME/models/jaeger-training-data/gemmaomni-cache-v1/ami_overlap/manifest.jsonl" \
    --split ami_overlap_feat --node stock-whisper-medium-stream-bargein-93h \
    --device mps --max-seconds 20 --limit 20000 --licence CC-BY-4.0

echo "=== 3/5 rebuild the domain mix, now with 4x more meeting audio ==="
$PY -u training/build_domain_mix.py --hours 120 --out domainmix

echo "=== 4/5 train on the balanced mix ==="
$PY -u training/context_train.py ce --split domainmix --steps 10000 \
    --resume checkpoints/KEYPOINT_stream_bargein_3.136pct.npz \
    --save adapter_domain.npz --log-every 500

echo "=== 5/5 re-benchmark against the baseline ==="
$PY -u eval/benchmark_suite.py --label domain-round1-$(date +%Y%m%d) \
    --adapter checkpoints/adapter_domain.npz || true
echo "=== domain round complete ==="
