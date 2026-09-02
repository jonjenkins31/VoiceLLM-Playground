#!/usr/bin/env python3
"""Teacher-independent quality signal: agreement with Whisper's own decoder.

A distillation teacher is scaffolding with an expiry date. It helps until the
student matches it; past that point it is a ceiling, not a guide. So quality
has to be confirmable WITHOUT it.

Whisper's decoder is the right reference for that, and it is the strongest one
available: reading the same encoder states our adapter reads, it scores 0.49%
in the production cascade. It is the practical stand-in for the information
ceiling.

Two uses:

  metric   agreement on ANY audio, including untranscribed domains (AMI, room
           captures) where no human label exists. This is how in-domain quality
           gets measured at all — the failure we care about (16.67% room vs
           7.94% clean) lives in audio nobody transcribed.

  gap      on labelled audio, report student-vs-human AND whisper-vs-human side
           by side. The distance between them is the headroom the adapter has
           left; when it closes, the encoder — not the adapter — is the limit.

NOT a training target by default. A wrong pseudo-label is reproduced
faithfully, and the repo's data rule is that human labels beat volume. Use it
to measure; use human transcripts to train.

    python whisper_agreement.py --adapter <npz> --split devclean --limit 24
    python whisper_agreement.py --adapter <npz> --split ami --limit 24
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
from paths import CACHE, CHECKPOINTS  # noqa: E402
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT))
import mlx_audio_streaming as mas                       # noqa: E402
import gemmaomni_adapter as ca                          # noqa: E402

TRANSCRIBE = ("\n\nTranscribe the audio exactly. Reply with the transcript "
              "text only — no preamble, no corrections, no commentary.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--split", default="devclean")
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--whisper", default="large-v3-turbo")
    ap.add_argument("--force-gpu", action="store_true")
    args = ap.parse_args()

    from gpu_guard import refuse_gpu_contention
    refuse_gpu_contention(args.force_gpu)

    rows = [json.loads(l) for l in
            (CACHE / args.split / "manifest.jsonl").read_text().splitlines()
            if l.strip()]
    rows = [r for r in rows if r.get("audio")][: args.limit]
    if not rows:
        raise SystemExit("no audio rows; precompute with --save-audio")
    labelled = [r for r in rows if r.get("text")]

    # -- our adapter -------------------------------------------------------
    t = ca.CleanroomTranscriber(Path(args.adapter))
    t.prepare_worker()
    rendered = t.tokenizer.apply_chat_template(
        [{"role": "user", "content": mas.AUDIO_MARKER + TRANSCRIBE}],
        tokenize=False, add_generation_prompt=True)
    pre, suf = rendered.split(mas.AUDIO_MARKER, 1)
    t.prefix_ids = t.tokenizer.encode(pre, add_special_tokens=False)
    t.suffix_ids = t.tokenizer.encode(suf, add_special_tokens=False)

    ours, audio_cache = [], []
    for row in rows:
        pcm, sr = sf.read(row["audio"], dtype="float32")
        if pcm.ndim > 1:
            pcm = pcm[:, 0]
        if sr != mas.SAMPLE_RATE:
            idx = np.linspace(0, len(pcm) - 1,
                              int(len(pcm) * mas.SAMPLE_RATE / sr))
            pcm = pcm[idx.astype(int)].astype(np.float32)
        audio_cache.append(pcm)
        t.max_tokens = max(8, int(row.get("seconds", 5) * 2.8 * 1.6))
        ours.append(t.transcribe(pcm)[0])
    del t

    # -- Whisper's own decoder --------------------------------------------
    from pywhispercpp.model import Model as WModel
    wm = WModel(args.whisper, print_realtime=False, print_progress=False)
    theirs = [" ".join(s.text for s in wm.transcribe(p, language="en")).strip()
              for p in audio_cache]

    def wer(refs, hyps) -> tuple[float, int, int]:
        e = w = 0
        for r, h in zip(refs, hyps):
            rw = mas._words(r)
            e += mas._word_distance(rw, mas._words(h))
            w += len(rw)
        return 100.0 * e / max(1, w), e, w

    agree, ae, aw = wer(theirs, ours)
    print(f"\nsplit {args.split}, {len(rows)} clips")
    print(f"  agreement with Whisper decoder : {agree:6.2f}%  "
          f"({ae} edits / {aw} words)")
    if labelled:
        idx = [rows.index(r) for r in labelled]
        s_h, _, _ = wer([r["text"] for r in labelled], [ours[i] for i in idx])
        w_h, _, _ = wer([r["text"] for r in labelled], [theirs[i] for i in idx])
        print(f"  student vs human               : {s_h:6.2f}%")
        print(f"  whisper vs human               : {w_h:6.2f}%   <- the practical ceiling")
        print(f"  headroom the adapter has left  : {s_h - w_h:6.2f} points")
    else:
        print("  (no human transcripts in this split — agreement is the only "
              "signal, which is exactly why it exists)")
    print(f"\n  ours    : {ours[0][:100]!r}")
    print(f"  whisper : {theirs[0][:100]!r}")
    out = ROOT / f"agreement_{args.split}_{time.strftime('%H%M%S')}.json"
    out.write_text(json.dumps({"split": args.split, "clips": len(rows),
                               "agreement_wer": round(agree, 2),
                               "adapter": args.adapter}, indent=2))
    print(f"saved {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
