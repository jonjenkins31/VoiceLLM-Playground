#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
PY=../../.venv/bin/python
echo "=== 1: mixes incl. self-echo (agent hearing itself) ==="
$PY training/make_overlap_data.py --count 4000 --out bargein_train --seed 11
echo "=== 2: encode ==="
$PY training/gemmaomni_train.py precompute --local gemmaomni_cache50/bargein_train/audio \
    --split bargein_feat --no-transcript --limit 4000 --max-seconds 20 \
    --device mps --licence CC-BY-4.0
echo "=== 3: join ==="
$PY - <<'PYJOIN'
import json
from pathlib import Path
c = Path("gemmaomni_cache50")
feat = {json.loads(l)["id"]: json.loads(l)["feature"]
        for l in (c/"bargein_feat"/"manifest.jsonl").read_text().splitlines() if l.strip()}
rows, n = [], 0
for l in (c/"bargein_train"/"manifest.jsonl").read_text().splitlines():
    if not l.strip(): continue
    r = json.loads(l)
    if r["id"] in feat: r["feature"] = feat[r["id"]]; n += 1
    rows.append(r)
(c/"bargein_train"/"manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows)+"\n")
print(f"joined {n}/{len(rows)}")
PYJOIN
echo "=== 4: train heads + self-projection (trunk still frozen) ==="
$PY -u training/train_heads.py --split bargein_train --steps 6000 --save adapter_bargein.npz
echo "=== 5: REGRESSION — transcription must not move ==="
$PY eval/matched_eval.py --adapter ~/models/jaeger-cleanroom/adapter_bargein.npz \
    --ids /tmp/matched_ids.json 2>&1 | grep -aE "condition|-> WER|VERDICT"
echo "=== barge-in stage complete ==="
