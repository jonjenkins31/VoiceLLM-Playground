#!/bin/bash
# PATIENT corpus prep: waits until memory is free AND the parallel effort is
# not training, then builds the mixed 600h-drawn corpus on CPU. Safe to leave
# running for hours; it only acts when the machine is quiet.
cd "/Users/jonathanjenkins/GITHUB/VoiceLLM-Playground/Omni Model/gemmaomni"
PY=../../.venv/bin/python

quiet() {
  FREE=$(vm_stat | awk '/Pages free/{f=$3} /Pages inactive/{i=$3} END{print int((f+i)*4096/1073741824)}')
  [ "$FREE" -ge 6 ] || return 1
  ! pgrep -f "stock_whisper_gemma.py|prepare_paired_audio.py|omni.py --bench" >/dev/null
}

echo "waiting for train-other-500 extraction…"
until [ -d ~/datasets/librispeech/LibriSpeech/train-other-500 ] && \
      ! pgrep -f "tar xzf train-other-500" >/dev/null; do sleep 60; done
echo "extracted: $(find ~/datasets/librispeech/LibriSpeech/train-other-500 -name '*.flac' | wc -l) flac files"

echo "waiting for a quiet machine (>=6GB free, no parallel training)…"
until quiet; do sleep 120; done
echo "machine quiet — building caches on CPU"

$PY training/gemmaomni_train.py precompute --local ~/datasets/librispeech/LibriSpeech/train-other-500 \
    --split trainother --limit 8000 --max-seconds 12 --device cpu --licence CC-BY-4.0
until quiet; do sleep 120; done
$PY training/gemmaomni_train.py precompute --local ~/datasets/ami \
    --split ami --no-transcript --limit 2500 --max-seconds 12 --device cpu \
    --save-audio --licence CC-BY-4.0
until quiet; do sleep 120; done
$PY training/gemmaomni_train.py precompute --local ~/datasets/librispeech/LibriSpeech/train-clean-100 \
    --split train100aug --limit 5000 --max-seconds 12 --augment --augment-snr 5,20 \
    --device cpu --licence CC-BY-4.0

echo "merging labelled splits into mix600…"
$PY - <<'PYMIX'
import json
from pathlib import Path
cache = Path("gemmaomni_cache50")
out = cache / "mix600"; out.mkdir(exist_ok=True)
rows = []
for split in ("train100", "trainother", "train100aug"):
    mf = cache / split / "manifest.jsonl"
    if mf.exists():
        got = [json.loads(l) for l in mf.read_text().splitlines() if l.strip()]
        labelled = [r for r in got if r.get("text")]
        rows += labelled
        print(f"  {split}: {len(labelled)} labelled rows")
# AMI is unlabelled — usable by distillation, NOT by CE/KL; kept separate.
(out / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
print(f"mix600: {len(rows)} rows, {sum(r['seconds'] for r in rows)/3600:.1f}h")
PYMIX
echo "=== patient prep complete ==="
