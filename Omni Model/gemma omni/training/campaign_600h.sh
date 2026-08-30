#!/usr/bin/env bash
# THE 600-HOUR CAMPAIGN — waits for a free machine, then runs itself.
#
# Goal: push the context adapter to the limit of this architecture, and close
# the room-domain gap that is currently the glaring deficit (54.3% on live room
# audio vs the bridge's 13.98%, while WINNING on clean speech at 7.55%).
#
# Why so much precompute first: the 600h is downloaded but not feature-cached,
# and the cache is the real bottleneck. Precompute is CPU-only (no Metal), so
# it cannot corrupt anyone's timing measurements.
#
# Diagnosis driving the data mix: ctx-CE trained ONLY on clean <=12s read
# speech — no reverb, no noise, no overlap. The bridge survives rooms because
# its campaign was multi-domain. So the mix is deliberately ~50% degraded:
#   clean read speech      generalisation base (already cached)
#   ROOM-AUGMENTED clean   RIR convolution + MUSAN noise  <- the room fix
#   train-other-500        harder speakers/recordings
#   AMI meetings           real rooms, real overlap (distill-only: no labels)
set -e
cd "$(dirname "$0")/.."
PY=../../.venv/bin/python
LIBRI=~/datasets/librispeech/LibriSpeech

free_gb() { vm_stat | awk '/Pages free/{f=$3} /Pages inactive/{i=$3} \
  END{print int((f+i)*4096/1073741824)}'; }
theirs() {
  # Must be a real interpreter invocation. Matching bare job names hit the
  # other agent's IDE process, whose command line contained the names as
  # pasted prompt TEXT — a false positive that blocked this campaign.
  ps -Ao command | grep -qE "^(python|.*/python[0-9.]*|bash|/bin/bash) .*(training/run\.sh|stock_whisper_gemma\.py|research/sweep\.sh|prepare_paired_audio\.py)"
}

echo "=== waiting for the parallel effort to finish (checking every 2 min) ==="
while theirs; do sleep 120; done
echo "machine free at $(date +%H:%M), $(free_gb)GB available"

# ---------- CPU precompute (no Metal; safe even if they restart) ----------
echo "=== A: room-augmented clean speech (the room-gap fix) ==="
$PY training/gemmaomni_train.py precompute --local "$LIBRI/train-clean-100" \
    --split train100aug --limit 6000 --max-seconds 12 --augment \
    --augment-snr 3,20 --device cpu --licence CC-BY-4.0 || true

echo "=== B: train-other-500 (harder acoustics, 500h source) ==="
$PY training/gemmaomni_train.py precompute --local "$LIBRI/train-other-500" \
    --split trainother --limit 10000 --max-seconds 12 --device cpu \
    --licence CC-BY-4.0 || true

echo "=== C: train-other-500, ALSO room-augmented ==="
$PY training/gemmaomni_train.py precompute --local "$LIBRI/train-other-500" \
    --split trainotheraug --limit 5000 --max-seconds 12 --augment \
    --augment-snr 3,20 --device cpu --licence CC-BY-4.0 || true

echo "=== D: AMI meetings (real rooms/overlap; unlabelled -> distill only) ==="
$PY training/gemmaomni_train.py precompute --local ~/datasets/ami --split ami \
    --no-transcript --limit 3000 --max-seconds 12 --device cpu \
    --save-audio --licence CC-BY-4.0 || true

echo "=== E: merge labelled splits into mix600 ==="
$PY - <<'PYMIX'
import json
from pathlib import Path
cache = Path("gemmaomni_cache50")
rows, seen = [], set()
for split in ("train100", "train100aug", "trainother", "trainotheraug"):
    mf = cache / split / "manifest.jsonl"
    if not mf.exists():
        continue
    got = [json.loads(l) for l in mf.read_text().splitlines() if l.strip()]
    keep = []
    for r in got:
        # augmented copies share ids with their clean source; namespace by split
        key = (split, r["id"])
        if r.get("text") and key not in seen:
            seen.add(key)
            r["mix_source"] = split
            keep.append(r)
    rows += keep
    print(f"  {split}: {len(keep)} labelled rows")
out = cache / "mix600"; out.mkdir(exist_ok=True)
(out / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
aug = sum(1 for r in rows if r.get("augment"))
print(f"mix600: {len(rows)} rows, {sum(r['seconds'] for r in rows)/3600:.1f}h, "
      f"{100*aug/max(1,len(rows)):.0f}% room-degraded")
PYMIX

# ---------- GPU training (guard re-checked; they may have restarted) ----------
echo "=== waiting again for a free GPU before training ==="
while theirs; do sleep 120; done

CTX=~/models/jaeger-cleanroom/adapter_ctx_ce.step001500.npz
echo "=== F: context distill on the mixed corpus (incl. AMI, unlabelled) ==="
$PY -u training/context_train.py distill --split mix600 --steps 15000 \
    --resume ~/models/jaeger-cleanroom/adapter_ctx_distill.npz \
    --log-every 2000 --checkpoint-every 5000 --save adapter_ctx600_distill.npz

echo "=== G: CE+KL on the mixed corpus, from the 7.55% checkpoint ==="
# Resuming the WINNING checkpoint, now with room-degraded data in the mix.
$PY -u training/context_train.py ce --split mix600 --steps 12000 --resume "$CTX" \
    --text-teacher-weight 0.5 --log-every 250 --checkpoint-every 1000 \
    --save adapter_ctx600_ce.npz

echo "=== H: sweep every checkpoint on held-out clean speech ==="
$PY sweep_checkpoints.py --pattern 'adapter_ctx600_ce*' --split devclean \
    --limit 48 --scale divided

echo "=== I: the deficit test — live room capture, new vs old ==="
CAP=$(ls -t live_room_eval_*.wav | head -1)
BEST=$(ls -t ~/models/jaeger-cleanroom/adapter_ctx600_ce* | head -1)
$PY compare_tracks.py --audio "$CAP" --cleanroom-adapter "$BEST"

echo "=== J: dual probe + Whisper-agreement headroom ==="
$PY eval_transcript_answer.py --adapter "$BEST" --scale divided
$PY whisper_agreement.py --adapter "$BEST" --split devclean --limit 48
echo "=== CAMPAIGN COMPLETE ==="
