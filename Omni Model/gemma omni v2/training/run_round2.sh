#!/usr/bin/env bash
# Round 2: fix the read regression and the instruction collapse, then retrain
# the perception heads on REAL meeting overlap instead of synthetic mixes.
set -e
cd "$(dirname "$0")/.."
PY=../../.venv/bin/python
export JAEGER_GPU_WINDOW=YES

echo "=== 1/4 join real-AMI overlap labels to their cached features ==="
$PY - <<'PYJOIN'
import json, os
from pathlib import Path
C = Path.home()/"models/jaeger-training-data/gemmaomni-cache-v1"
src = {json.loads(l)["id"]: json.loads(l)
       for l in (C/"ami_overlap"/"manifest.jsonl").read_text().splitlines() if l.strip()}
rows, filled = [], 0
for l in (C/"ami_overlap_feat"/"manifest.jsonl").read_text().splitlines():
    if not l.strip(): continue
    r = json.loads(l); s = src.get(r["id"])
    if s:
        for k in ("overlap","speaker_change","turn_end","self_speech","frames"):
            if k in s: r[k] = s[k]
        filled += 1
    rows.append(r)
(C/"ami_overlap_feat"/"manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows)+"\n")
missing = [r["id"] for r in rows if "speaker_change" not in r]
print(f"joined {filled}/{len(rows)}; {len(missing)} still missing labels")
assert not missing, "refusing: incomplete head labels would train heads to never fire"
PYJOIN

echo "=== 2/4 train: read floor 16%, prompt variety on ==="
$PY -u training/context_train.py ce --split mix_round2 --steps 4000 \
    --resume checkpoints/adapter_balanced.step004000.npz \
    --prompt-variety --save adapter_round2.npz --log-every 500

echo "=== 3/4 retrain heads on REAL meeting overlap (trunk frozen) ==="
$PY -u training/train_heads.py --split ami_overlap_feat --steps 6000 \
    --keypoint checkpoints/adapter_round2.npz --save adapter_round2_heads.npz

echo "=== 4/4 benchmark ==="
$PY -u eval/benchmark_suite.py --label round2-$(date +%Y%m%d) \
    --adapter checkpoints/adapter_round2_heads.npz
$PY -u eval/eval_bargein.py --split ami_overlap_feat \
    --adapter checkpoints/adapter_round2_heads.npz || true
echo "=== ROUND 2 COMPLETE ==="
