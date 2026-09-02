#!/usr/bin/env bash
# SCALE-UP: the honest response to being 2.8 points behind the bridge on
# matched clips (10.39% vs 7.59%). Root cause is data volume — the context
# adapter trained on ~10h of clean read speech; the bridge had 46h
# multi-domain. This precomputes a large multi-domain corpus on the GPU
# (~10x faster than CPU) and then trains on it.
set -e
cd "$(dirname "$0")/.."
PY=../../.venv/bin/python
LIBRI=~/datasets/librispeech/LibriSpeech

echo "=== A: train-other-500 clean (harder speakers, 500h source) ==="
$PY training/gemmaomni_train.py precompute --local "$LIBRI/train-other-500" \
    --split trainother --limit 22000 --max-seconds 12 --device mps \
    --licence CC-BY-4.0 || true

echo "=== B: train-other-500 ROOM-AUGMENTED (RIR + MUSAN) ==="
$PY training/gemmaomni_train.py precompute --local "$LIBRI/train-other-500" \
    --split trainotheraug --limit 12000 --max-seconds 12 --augment \
    --augment-snr 3,20 --device mps --licence CC-BY-4.0 || true

echo "=== C: train-clean-100 ROOM-AUGMENTED (the room-gap fix) ==="
$PY training/gemmaomni_train.py precompute --local "$LIBRI/train-clean-100" \
    --split train100aug --limit 10000 --max-seconds 12 --augment \
    --augment-snr 3,20 --device mps --licence CC-BY-4.0 || true

echo "=== D: merge everything labelled into mix1000 ==="
$PY - <<'PYMIX'
import json
from pathlib import Path
cache = Path("gemmaomni_cache50")
rows, seen = [], set()
for split in ("train100", "trainother", "trainotheraug", "train100aug"):
    mf = cache / split / "manifest.jsonl"
    if not mf.exists(): continue
    keep = []
    for l in mf.read_text().splitlines():
        if not l.strip(): continue
        r = json.loads(l)
        key = (split, r["id"])
        if r.get("text") and key not in seen:
            seen.add(key); r["mix_source"] = split; keep.append(r)
    rows += keep
    print(f"  {split}: {len(keep)}")
out = cache / "mix1000"; out.mkdir(exist_ok=True)
(out / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
aug = sum(1 for r in rows if r.get("augment"))
print(f"mix1000: {len(rows)} clips, {sum(r['seconds'] for r in rows)/3600:.1f}h, "
      f"{100*aug/max(1,len(rows)):.0f}% room-degraded")
PYMIX

echo "=== E: context distill on the big mix ==="
$PY -u training/context_train.py distill --split mix1000 --steps 25000 \
    --resume ~/models/jaeger-cleanroom/adapter_ctx_distill.npz \
    --log-every 2500 --checkpoint-every 8000 --save adapter_1000_distill.npz

echo "=== F: CE+KL on the big mix, from the best context checkpoint ==="
$PY -u training/context_train.py ce --split mix1000 --steps 20000 \
    --resume ~/models/jaeger-cleanroom/adapter_ctx_ce.step001500.npz \
    --text-teacher-weight 0.5 --log-every 250 --checkpoint-every 1000 \
    --save adapter_1000_ce.npz
echo "=== SCALE-UP TRAINING COMPLETE ==="
