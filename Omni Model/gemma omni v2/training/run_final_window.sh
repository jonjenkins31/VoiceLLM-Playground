#!/usr/bin/env bash
# The last training window before production testing.
#
# Order is deliberate and not rearrangeable:
#
#   1. RE-MEASURE FIRST. Every number we hold was produced with a token cap of
#      4.48 tok/s, which starved 27% of clips and 12 of 64 AMI clips outright.
#      The domain mixer ALLOCATES TRAINING DATA FROM THOSE NUMBERS, so building
#      a mix before re-measuring would spend the last window optimising against
#      a measurement artefact.
#   2. FREE WINS BEFORE PAID ONES. Weight interpolation costs no training. If a
#      soup already recovers read speech without losing meetings, the training
#      run starts from a better point.
#   3. THEN train, once, from the best available start.
#
# Each stage skips if its output exists, so the script is resumable.
set -e
cd "$(dirname "$0")/.."
PY=../../.venv/bin/python
export JAEGER_GPU_WINDOW=YES
STAMP=$(date +%Y%m%d)
say() { echo; echo "=============== $* ==============="; }

have() { ls benchmark_results/$1-*.json >/dev/null 2>&1; }

say "1/7 re-measure both endpoints with the corrected token budget"
for pair in "keypoint:checkpoints/KEYPOINT_stream_bargein_3.136pct.npz" \
            "round1:checkpoints/adapter_balanced.step004000.npz"; do
    name=${pair%%:*}; ckpt=${pair#*:}
    if have "fixed-$name"; then echo "  $name already measured, skipping"; continue; fi
    $PY -u eval/benchmark_suite.py --label "fixed-$name-$STAMP" --adapter "$ckpt"
done

say "2/7 sweep the soups on the two decisive gates only"
# read speech is what round 1 lost; meetings are what it won. Any soup worth
# training from must hold both, so those two gates settle it and the other
# three would only cost time.
for a in 020 035 050 065; do
    if have "soup$a"; then echo "  soup $a already measured, skipping"; continue; fi
    $PY -u eval/benchmark_suite.py --label "soup$a-$STAMP" \
        --adapter checkpoints/soup_a${a}.npz \
        --gates devclean64,ami64 --skip-cases12
done

say "3/7 pick the best start and report the frontier"
BEST=$($PY - <<'PYPICK'
import json, glob, sys
from pathlib import Path
def wer(label, gate):
    f = glob.glob(f"benchmark_results/{label}*-{gate}.json")
    return 100*json.loads(Path(f[0]).read_text())["wer"] if f else None
cands = [("checkpoints/KEYPOINT_stream_bargein_3.136pct.npz", "fixed-keypoint"),
         ("checkpoints/adapter_balanced.step004000.npz", "fixed-round1")]
cands += [(f"checkpoints/soup_a{a}.npz", f"soup{a}") for a in ("020","035","050","065")]
rows = []
for path, label in cands:
    d, m = wer(label, "devclean64"), wer(label, "ami64")
    if d is None or m is None: continue
    rows.append((path, label, d, m, max(d, m)))          # worst-gate score
print("  candidate            dev-clean    AMI    worst", file=sys.stderr)
for p, l, d, m, w in rows:
    print(f"  {l:18s} {d:8.2f}% {m:7.2f}% {w:7.2f}%", file=sys.stderr)
best = min(rows, key=lambda r: r[4]) if rows else (cands[1][0],)
print(best[0])
PYPICK
)
echo "  starting training from: $BEST"

say "4/7 rebuild the domain mix from the CORRECTED numbers"
LATEST=$(ls -t benchmark_results/fixed-round1-*.json 2>/dev/null | head -1)
LABEL=$(basename "${LATEST%-*}" 2>/dev/null || echo "")
$PY -u training/build_domain_mix.py --balance-by-error benchmark_results \
    --results-label "${LABEL:-fixed-round1}" --auto-hours --hours 120 \
    --max-repeat 3 --floor 0.16 --out mix_final

say "5/7 train once, with prompt variety and the raised read floor"
if [ ! -f checkpoints/adapter_final.npz ]; then
    $PY -u training/context_train.py ce --split mix_final --steps 4000 \
        --resume "$BEST" --prompt-variety \
        --save adapter_final.npz --log-every 500
else
    echo "  adapter_final.npz exists, skipping"
fi

say "6/7 retrain perception heads on REAL meeting overlap"
$PY - <<'PYJOIN'
import json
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
(C/"ami_overlap_feat"/"manifest.jsonl").write_text(
    "\n".join(json.dumps(r) for r in rows) + "\n")
missing = [r["id"] for r in rows if "speaker_change" not in r]
print(f"  joined {filled}/{len(rows)}; {len(missing)} missing")
assert not missing, "refusing: incomplete labels would train a head to never fire"
PYJOIN
$PY -u training/train_heads.py --split ami_overlap_feat --steps 6000 \
    --keypoint checkpoints/adapter_final.npz --save adapter_final_heads.npz

say "7/7 full battery on the final candidate"
$PY -u eval/benchmark_suite.py --label "final-$STAMP" \
    --adapter checkpoints/adapter_final_heads.npz
$PY -u eval/eval_bargein.py --split ami_overlap_feat \
    --adapter checkpoints/adapter_final_heads.npz || true
$PY -u eval/analyze_results.py --dir benchmark_results || true

say "WINDOW COMPLETE"
echo "The test-clean lockbox (2603 clips) is still SEALED."
echo "Spend it once, on the selected candidate only:"
echo "  $PY eval/benchmark_suite.py --label lockbox --lockbox \\"
echo "      --adapter checkpoints/adapter_final_heads.npz --gates '' --skip-cases12"
