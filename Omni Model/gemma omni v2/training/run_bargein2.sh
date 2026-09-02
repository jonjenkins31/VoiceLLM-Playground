#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
PY=../../.venv/bin/python
echo "=== join cached features (audio unchanged; only labels were wrong) ==="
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
sc = {}
for r in rows[-400:]:
    d = sc.setdefault(r["scenario"], [0,0])
    d[0] += sum(r["overlap"]); d[1] += len(r["overlap"])
for k,(p,t) in sorted(sc.items()):
    print(f"  holdout {k:12s} overlap-positive frames {p:5d}/{t:6d} ({100*p/max(1,t):.1f}%)")
PYJOIN
echo "=== retrain heads on corrected labels ==="
$PY -u training/train_heads.py --split bargein_train --steps 6000 --save adapter_bargein.npz
echo "=== self-voice A/B ==="
$PY -u eval/eval_bargein.py --split bargein_train
echo "=== regression ==="
$PY eval/matched_eval.py --adapter ~/models/jaeger-cleanroom/adapter_bargein.npz \
    --ids /tmp/matched_ids.json 2>&1 | grep -aE "condition|-> WER|VERDICT"
echo "=== bargein v2 complete ==="
