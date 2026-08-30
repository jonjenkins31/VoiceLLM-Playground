#!/usr/bin/env bash
# Capabilities-first sequence: build streaming + perception, THEN regression-test.
set -e
cd "$(dirname "$0")/.."
PY=../../.venv/bin/python
echo "=== 1: synthesise two-speaker mixes with exact frame labels ==="
$PY training/make_overlap_data.py --count 3000 --out overlap_train
echo "=== 2: encode them (same stock Whisper front end) ==="
$PY training/gemmaomni_train.py precompute --local gemmaomni_cache50/overlap_train/audio \
    --split overlap_feat --no-transcript --limit 3000 --max-seconds 20 \
    --device mps --licence CC-BY-4.0
echo "=== 3: join features back onto the labelled manifest ==="
$PY - <<'PYJOIN'
import json
from pathlib import Path
c = Path("gemmaomni_cache50")
feat = {json.loads(l)["id"]: json.loads(l)["feature"]
        for l in (c/"overlap_feat"/"manifest.jsonl").read_text().splitlines() if l.strip()}
rows, joined = [], 0
for l in (c/"overlap_train"/"manifest.jsonl").read_text().splitlines():
    if not l.strip(): continue
    r = json.loads(l)
    if r["id"] in feat:
        r["feature"] = feat[r["id"]]; joined += 1
    rows.append(r)
(c/"overlap_train"/"manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows)+"\n")
print(f"joined features onto {joined}/{len(rows)} mixes")
PYJOIN
echo "=== 4: train heads (trunk FROZEN — transcription cannot regress) ==="
$PY -u training/train_heads.py --split overlap_train --steps 3000
echo "=== 5: REGRESSION TEST — transcription on the matched 128 clips ==="
$PY eval/matched_eval.py --adapter ~/models/jaeger-cleanroom/adapter_streaming_heads.npz \
    --ids /tmp/matched_ids.json
echo "=== perception stage complete ==="
