#!/usr/bin/env python3
"""Label speech as DEVICE-DIRECTED or HUMAN-DIRECTED, for the `directed` head.

The wake phrase answers "is this for me?" reliably and unnaturally — it makes
you address a machine every turn. For a companion in a shared room the real
question is whether the TURN was aimed at the agent, and that is learnable:
people speak to devices differently from how they speak to each other. Device
speech is more carefully articulated, more canonical in syntax, and far less
disfluent.

Both classes are already encoded at the 1024-d boundary:

    DEVICE  MINDS-14 banking commands   "i would like to set up a joint account"
    HUMAN   AMI meetings, VoxPopuli     "there's too much gear"  "can't draw"

## The confound this script exists to control

MINDS is entirely banking, AMI is entirely meetings. A head trained on that
split can reach high accuracy by learning BANKING VOCABULARY rather than
directedness, and would then fail on "what's the weather" — the exact case it
is meant to serve. Nothing in the pooled accuracy would reveal this.

Two defences, both applied here:

  1. A HELD-OUT DEVICE SET FROM A DIFFERENT DOMAIN (cases12 spoken questions:
     "what is the capital of France?"). If the head learned directedness it
     transfers; if it learned banking it collapses. This is the number worth
     reporting, and it is deliberately not part of training.
  2. LENGTH AND LEXICAL BALANCE. Device clips are shorter on average, so the
     head could learn "short = for me". Clips are matched by duration bucket
     so length carries no information about the label.

    python training/build_addressee_data.py
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
from paths import CACHE, SHARED_DATA  # noqa: E402

DEVICE_POOLS = ["stock-whisper-medium-supplemental-v1/mindsvox_train"]
HUMAN_POOLS = [
    "stock-whisper-medium-expanded-v1/ami5_train",
    "gemmaomni-cache-v1/ami_clean_feat",
    "stock-whisper-medium-voxpopuli33-v1/voxpopuli33",
]
# never train on anything a benchmark scores
EXCLUDE = [
    "stock-whisper-medium-eval-v1/mindsvox_validation",
    "stock-whisper-medium-expanded-v1/ami5_train_validation",
    "stock-whisper-medium-voxpopuli33-v1/voxpopuli33_validation",
]


def read(rel: str) -> list[dict]:
    split = SHARED_DATA / rel
    m = split / "manifest.jsonl"
    if not m.is_file():
        return []
    rows = [json.loads(l) for l in m.read_text().splitlines() if l.strip()]
    for r in rows:
        f = r.get("feature")
        if f and not Path(f).is_absolute():
            r["feature"] = str((split / f).resolve())
    return [r for r in rows if r.get("feature") and r.get("text")]


def bucket(seconds: float) -> int:
    """Duration buckets used to balance the two classes."""
    for i, edge in enumerate((2.0, 4.0, 6.0, 9.0)):
        if seconds < edge:
            return i
    return 4


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="addressee")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    banned = set()
    for rel in EXCLUDE:
        banned.update(str(r.get("id", "")) for r in read(rel))
    print(f"excluded {len(banned)} evaluation ids")

    device, human = [], []
    for rel in DEVICE_POOLS:
        for r in read(rel):
            if str(r.get("id")) not in banned:
                r["directed"] = 1
                device.append(r)
    for rel in HUMAN_POOLS:
        for r in read(rel):
            if str(r.get("id")) not in banned:
                r["directed"] = 0
                human.append(r)
    print(f"device-directed {len(device):6d} clips")
    print(f"human-directed  {len(human):6d} clips")

    # Balance BY DURATION BUCKET, not just by count: device clips skew short,
    # and a head that learns "short means for me" would score well here and
    # fail on a long question.
    rng = random.Random(args.seed)
    by_bucket = defaultdict(lambda: ([], []))
    for r in device:
        by_bucket[bucket(r.get("seconds", 0))][0].append(r)
    for r in human:
        by_bucket[bucket(r.get("seconds", 0))][1].append(r)

    picked = []
    print(f"\n{'bucket':>8} {'device':>8} {'human':>8} {'kept each':>10}")
    for b in sorted(by_bucket):
        d, h = by_bucket[b]
        n = min(len(d), len(h))
        if n == 0:
            print(f"{b:>8} {len(d):8d} {len(h):8d} {'0 (skip)':>10}")
            continue
        rng.shuffle(d)
        rng.shuffle(h)
        picked += d[:n] + h[:n]
        print(f"{b:>8} {len(d):8d} {len(h):8d} {n:10d}")

    rng.shuffle(picked)
    out_dir = CACHE / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "manifest.jsonl").open("w") as fh:
        for i, r in enumerate(picked):
            fh.write(json.dumps({
                "id": f"addr_{i:06d}_{r.get('id','')}",
                "feature": r["feature"], "text": r["text"],
                "seconds": r.get("seconds"), "directed": r["directed"],
                "source": r.get("source", "")}) + "\n")

    hours = sum(r.get("seconds", 0) for r in picked) / 3600
    pos = sum(r["directed"] for r in picked)
    print(f"\n{len(picked)} clips, {hours:.1f}h -> {out_dir/'manifest.jsonl'}")
    print(f"  {pos} device / {len(picked)-pos} human — balanced by construction")
    print("\nThe number that matters is NOT accuracy here. It is accuracy on "
          "cases12,\na device-directed set from a different domain, which is "
          "what separates\n'learned directedness' from 'learned banking words'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
