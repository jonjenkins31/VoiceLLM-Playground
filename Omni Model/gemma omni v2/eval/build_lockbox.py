#!/usr/bin/env python3
"""Build a FROZEN, speaker-stratified lockbox manifest from LibriSpeech test-*.

Why test-clean and not dev-clean: dev-clean's first 24 clips were used to
select checkpoint step 1500, which makes them a selection set. The bridge's
128-clip comparison set is dev-clean too. A lockbox must be audio no
checkpoint decision has ever touched.

Deterministic by construction: clips are chosen by sorted speaker id then
sorted clip id, round-robin across speakers until the word budget is met. No
randomness, no seed to disagree about, and the manifest is written BEFORE any
model runs. Re-running reproduces it exactly.

    python build_lockbox.py --corpus test-clean --clips 256 --min-words 4000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
LIBRI = Path.home() / "datasets/librispeech/LibriSpeech"
_MARKERS = re.compile(r"[<\[\(](?:unk|noise|laughter|applause|silence|music|"
                      r"vocalized-noise|breath|cough|sil)[>\]\)]", re.I)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", _MARKERS.sub(" ", text or "")).strip().lower()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", default="test-clean")
    ap.add_argument("--clips", type=int, default=256)
    ap.add_argument("--min-words", type=int, default=4000)
    ap.add_argument("--max-seconds", type=float, default=20.0)
    ap.add_argument("--min-seconds", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = LIBRI / args.corpus
    if not root.exists():
        raise SystemExit(f"{root} not extracted yet")

    by_speaker: dict[str, list] = defaultdict(list)
    for trans in sorted(root.rglob("*.trans.txt")):
        for line in trans.read_text().splitlines():
            if not line.strip():
                continue
            cid, _, text = line.partition(" ")
            audio = trans.parent / f"{cid}.flac"
            if not audio.exists():
                continue
            info = sf.info(str(audio))
            secs = info.frames / info.samplerate
            if not (args.min_seconds <= secs <= args.max_seconds):
                continue
            by_speaker[cid.split("-")[0]].append(
                {"id": cid, "speaker": cid.split("-")[0],
                 "audio": str(audio), "seconds": round(secs, 2),
                 "text": normalize(text)})

    speakers = sorted(by_speaker)
    for s in speakers:
        by_speaker[s].sort(key=lambda r: r["id"])
    print(f"{args.corpus}: {len(speakers)} speakers, "
          f"{sum(len(v) for v in by_speaker.values())} eligible clips")

    # round-robin across speakers -> even coverage, fully deterministic
    picked, idx, words = [], 0, 0
    while len(picked) < args.clips or words < args.min_words:
        progressed = False
        for s in speakers:
            if idx < len(by_speaker[s]):
                r = by_speaker[s][idx]
                picked.append(r)
                words += len(r["text"].split())
                progressed = True
                if len(picked) >= args.clips and words >= args.min_words:
                    break
        idx += 1
        if not progressed:
            break
        if len(picked) >= args.clips and words >= args.min_words:
            break

    out = Path(args.out or ROOT / f"lockbox_{args.corpus}.json")
    payload = {
        "corpus": f"librispeech:{args.corpus}",
        "selection": "deterministic round-robin over sorted speakers/ids",
        "frozen_before_inference": True,
        "clips": len(picked),
        "speakers": len(sorted({r["speaker"] for r in picked})),
        "reference_words": words,
        "filters": {"min_seconds": args.min_seconds,
                    "max_seconds": args.max_seconds},
        "rows": picked,
    }
    body = json.dumps(payload, indent=2)
    out.write_text(body)
    digest = hashlib.sha256(body.encode()).hexdigest()
    (out.parent / (out.stem + ".sha256")).write_text(digest + "\n")
    print(f"lockbox: {len(picked)} clips, "
          f"{payload['speakers']} speakers, {words} reference words")
    print(f"saved {out.name}\n  manifest sha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
