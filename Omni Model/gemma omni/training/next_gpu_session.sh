#!/usr/bin/env bash
# NEXT WINDOW — the <5% campaign. One command; refuses to start if the
# parallel effort holds the GPU (FORCE_GPU=1 overrides).
#
#   bash next_gpu_session.sh                      # priority 1 only
#   WIDE=1 bash next_gpu_session.sh               # + wide pipeline after
#   STEPS=8000 MINUTES=50 bash next_gpu_session.sh
#
# Where the last window ended: 22.60% held-out WER (distill 40k + CE 1k),
# BELOW the retired 22.88% teacher, with CE still falling steeply and frame
# diversity RISING (44.6 -> 55.3%). Practical ceiling measured at 2.97%
# (Whisper large-v3-turbo); headroom ~18 points.
#
# The three levers, in the order this script pulls them:
#   1. CE + text-equivalence KL, continued from the best checkpoint. KL's
#      teacher is Gemma READING THE TRUE TRANSCRIPT, so its ceiling is label
#      quality (<1%), not any embedding teacher's WER.
#   2. Bigger corpus if the memory-gated CPU prep has landed (mix of
#      train100 + other-500 + AMI + room-augmented; check split "mix600").
#   3. WIDE=1: the 14.7M-parameter pipeline (distill is cheap at 0.06s/step,
#      then CE+KL) — capacity is worth buying now that the objective has
#      headroom above any teacher.
set -e
cd "$(dirname "$0")/.."
PY=../../.venv/bin/python
STEPS="${STEPS:-6000}"
MINUTES="${MINUTES:-45}"
FORCE="${FORCE_GPU:+--force-gpu}"
BASE=~/models/jaeger-cleanroom/adapter_stage2_ce.step001000.npz

SPLIT=train100
[ -f gemmaomni_cache50/mix600/manifest.jsonl ] && SPLIT=mix600
echo "=== corpus: $SPLIT ==="

echo "=== 1: CE + text-KL from the 22.6% checkpoint ==="
( $PY -u training/gemmaomni_train.py train $FORCE --split "$SPLIT" --bucket train \
    --steps "$STEPS" --lr 2e-5 --warmup 100 --clip 1.0 --max-seconds 12 \
    --text-teacher-weight 0.5 --log-every 100 --probe-every 500 \
    --abort-below 0.75 --resume "$BASE" --checkpoint-every 500 \
    --save adapter_ce_kl.npz ) &
TRAIN_PID=$!
( sleep $((MINUTES * 60)); kill "$TRAIN_PID" 2>/dev/null ) &
WATCH=$!
wait "$TRAIN_PID" || true
kill "$WATCH" 2>/dev/null || true

echo "=== 2: sweep on held-out devclean ==="
$PY sweep_checkpoints.py $FORCE --pattern 'adapter_ce_kl*' --split devclean \
    --limit 24 --scale divided

echo "=== 3: dual probe + agreement on the best ==="
BEST=$(ls -t ~/models/jaeger-cleanroom/adapter_ce_kl* | head -1)
$PY eval_transcript_answer.py --adapter "$BEST" --scale divided
$PY whisper_agreement.py $FORCE --adapter "$BEST" --split devclean --limit 24

if [ -n "$WIDE" ]; then
  echo "=== 4: CONTEXT pipeline (41M, attention over frames) ==="
  # training/context_train.py is SELF-CONTAINED — two agents edit the shared trainers
  # and clobbered each other once already; this file shares nothing writable.
  $PY -u training/context_train.py distill $FORCE --split train100 --steps 20000 \
      --log-every 2000 --checkpoint-every 5000 --save adapter_ctx_distill.npz
  $PY -u training/context_train.py ce $FORCE --split "$SPLIT" --steps "$STEPS" \
      --text-teacher-weight 0.5 --log-every 100 --checkpoint-every 500 \
      --resume ~/models/jaeger-cleanroom/adapter_ctx_distill.npz \
      --save adapter_ctx_ce.npz
  $PY sweep_checkpoints.py $FORCE --pattern 'adapter_ctx_ce*' \
      --split devclean --limit 24 --scale divided
fi
echo "=== 5: NEW vs OLD — best checkpoint vs the bridge, identical audio ==="
CAP=$(ls -t live_room_eval_*.wav 2>/dev/null | head -1)
NEWBEST=$(ls -t ~/models/jaeger-cleanroom/adapter_ctx_ce* \
              ~/models/jaeger-cleanroom/adapter_ce_kl* 2>/dev/null | head -1)
if [ -n "$CAP" ] && [ -n "$NEWBEST" ]; then
  $PY compare_tracks.py --audio "$CAP" --cleanroom-adapter "$NEWBEST"
fi
echo "=== session complete ==="
