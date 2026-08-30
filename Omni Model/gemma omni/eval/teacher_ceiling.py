#!/usr/bin/env python3
"""What is our distillation TEACHER's own WER? A student cannot beat its teacher.

The GemmaOmni adapter regresses onto Gemma's native audio tower. If that tower
transcribes dev-clean at ~15%, our 62.5% is a training gap and more steps can
close it. If the tower itself scores 40%+, then WER is the wrong yardstick for
this branch — its teacher is optimised for ANSWERING (10/12 on spoken
questions), not transcription, and we should either switch teachers for an ASR
objective or judge this branch on answers instead.

The parallel effort distils from a MiniCPM-tuned projector that WAS tuned for
transcription, which may be the whole explanation for their 16.3% vs our 62.5%.

Same clips, same normaliser, same pooled-WER maths as `sweep_checkpoints.py`,
so the numbers sit on one scale.

    python teacher_ceiling.py --limit 24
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
sys.path.insert(0, str(ROOT.parent))
import mlx_audio_streaming as mas                       # noqa: E402

TRANSCRIBE = ("Transcribe the audio exactly. Reply with the transcript text "
              "only — no preamble, no corrections, no commentary.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="devclean")
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--force-gpu", action="store_true")
    args = ap.parse_args()

    from gpu_guard import refuse_gpu_contention
    refuse_gpu_contention(args.force_gpu)

    rows = [json.loads(l) for l in
            (CACHE / args.split / "manifest.jsonl").read_text().splitlines()
            if l.strip()]
    rows = [r for r in rows if r.get("audio") and r.get("text")][: args.limit]
    if not rows:
        raise SystemExit("no audio+text rows; precompute with --save-audio")

    from native_runtime import GemmaOmniConfig
    from native_runtime import NativeGemmaEngine

    print(f"measuring the TEACHER (Gemma native audio tower) on {len(rows)} "
          f"clips…", flush=True)
    eng = NativeGemmaEngine(JaegerAgentOmniConfig(max_new_tokens=96))
    edits = words = 0
    started = time.time()
    first = ""
    for i, row in enumerate(rows):
        pcm, sr = sf.read(row["audio"], dtype="float32")
        if pcm.ndim > 1:
            pcm = pcm[:, 0]
        if sr != mas.SAMPLE_RATE:
            idx = np.linspace(0, len(pcm) - 1,
                              int(len(pcm) * mas.SAMPLE_RATE / sr))
            pcm = pcm[idx.astype(int)].astype(np.float32)
        r = eng.infer(np.ascontiguousarray(pcm), mode="transcribe",
                      instruction=TRANSCRIBE)
        text = r.text.strip()
        if i == 0:
            first = text[:120]
        ref = mas._words(row["text"])
        edits += mas._word_distance(ref, mas._words(text))
        words += len(ref)
        if (i + 1) % 8 == 0:
            print(f"  {i + 1}/{len(rows)}  running "
                  f"{100.0 * edits / max(1, words):.2f}%", flush=True)

    wer = 100.0 * edits / max(1, words)
    print(f"\nTEACHER WER: {wer:.2f}%  ({edits} edits / {words} words, "
          f"{time.time() - started:.0f}s)")
    print(f"sample: {first!r}")
    print(f"reference: {rows[0]['text'][:120]!r}")
    print("\ninterpretation:")
    if wer < 25:
        print("  Teacher is a strong transcription target. Our gap is TRAINING —"
              "\n  more steps and a better corpus mix should close it.")
    else:
        print("  Teacher is weak at transcription, so WER is a poor yardstick"
              "\n  for this branch. Its strength is ANSWERING (10/12). Either"
              "\n  switch teachers for an ASR objective, or judge this branch"
              "\n  on the dual probe instead.")
    out = ROOT / f"teacher_ceiling_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"wer": round(wer, 2), "edits": edits,
                               "words": words, "clips": len(rows),
                               "split": args.split, "sample": first}, indent=2))
    print(f"saved {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
