#!/usr/bin/env python3
"""Matched Whisper-only WER — the source control for every adapter number.

Our pipeline reads Whisper encoder states. It cannot invent information the
encoder did not preserve, so the interesting quantity is not our WER but the
ADAPTER PENALTY: ours minus Whisper's own, on identical clips with an
identical tokenizer. A domain where the penalty is ~0 is solved; a domain
where Whisper is already bad is a source-quality problem no adapter fixes.

The parallel effort measured this in their harness and got 1-3 points penalty
on four corpora and ~19 on AMI. Reproducing it HERE matters because a
cross-harness comparison silently mixes in tokenizer, normalisation, decode
parameters and prompt. Same code, same clips, same `core/wer.py`, or the
subtraction is meaningless.

One caveat that must travel with every number this prints: the adapter
consumes frozen ENCODER states, while this baseline runs Whisper's DECODER.
A decoder mistake does not prove the encoder discarded the information — the
decoder is a lossy readout of it. That is why an adapter can occasionally beat
the decoder. Treat this as a strong warning signal and a data-gating
criterion, not a hard ceiling.

    python eval/whisper_baseline.py --gates devclean64,ami64
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT))
from paths import SHARED_DATA, RESULTS  # noqa: E402
import wer as W  # noqa: E402

GATES = {
    "devclean64":     ("stock-whisper-medium-eval-v1/devclean", 64),
    "mindsvox591":    ("stock-whisper-medium-eval-v1/mindsvox_validation", 591),
    "ami64":          ("stock-whisper-medium-expanded-v1/ami5_train_validation", 64),
    "clean360val128": ("stock-whisper-medium-clean360-v1/clean360_validation", 128),
    "novelvox128":    ("stock-whisper-medium-voxpopuli33-v1/voxpopuli33_validation", 128),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gates", default="all")
    ap.add_argument("--model", default="openai/whisper-medium",
                    help="the SAME checkpoint our node's encoder comes from")
    ap.add_argument("--label", default=None)
    ap.add_argument("--force-gpu", action="store_true")
    args = ap.parse_args()

    if os.environ.get("JAEGER_GPU_WINDOW") != "YES" and not args.force_gpu:
        raise SystemExit("REFUSING: set JAEGER_GPU_WINDOW=YES when the GPU is ours.")
    from gpu_guard import refuse_gpu_contention
    refuse_gpu_contention(args.force_gpu)

    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    import soundfile as sf

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"loading {args.model} (full model, decoder included) on {dev}", flush=True)
    proc = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.float16 if dev == "mps" else torch.float32)
    model = model.to(dev).eval()
    forced = proc.get_decoder_prompt_ids(language="en", task="transcribe")

    want = list(GATES) if args.gates == "all" else args.gates.split(",")
    label = args.label or f"whisper-baseline-{time.strftime('%Y%m%d')}"
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = {}

    for gate in want:
        rel, limit = GATES[gate]
        split_dir = SHARED_DATA / rel
        rows = [json.loads(l) for l in
                (split_dir / "manifest.jsonl").read_text().splitlines()
                if l.strip()][:limit]
        edits = words = 0
        per_clip = []
        t0 = time.time()
        for i, r in enumerate(rows):
            audio = r.get("audio")
            if not audio or not Path(audio).is_file():
                continue
            pcm, sr = sf.read(audio, dtype="float32")
            if pcm.ndim > 1:
                pcm = pcm[:, 0]
            if sr != 16000:
                idx = np.linspace(0, len(pcm) - 1, int(len(pcm) * 16000 / sr))
                pcm = pcm[idx.astype(int)].astype(np.float32)
            feats = proc(pcm, sampling_rate=16000, return_tensors="pt")
            inp = feats.input_features.to(dev, model.dtype)
            with torch.no_grad():
                ids = model.generate(inp, forced_decoder_ids=forced,
                                     max_new_tokens=200)
            hyp = proc.batch_decode(ids, skip_special_tokens=True)[0]
            ref_w = W.words(r["text"])
            e = W.distance(ref_w, W.words(hyp))
            edits += e
            words += len(ref_w)
            per_clip.append({"id": r.get("id"), "reference": r["text"],
                             "hypothesis": hyp.strip(), "edits": e,
                             "reference_words": len(ref_w),
                             "seconds": r.get("seconds")})
            if (i + 1) % 64 == 0:
                print(f"    {gate} {i+1}/{len(rows)} running "
                      f"{100.0*edits/max(1,words):.2f}%", flush=True)
        gate_wer = edits / max(1, words)
        summary[gate] = gate_wer
        (RESULTS / f"{label}-{gate}.json").write_text(json.dumps({
            "model": args.model, "split": rel.split("/")[-1], "gate": gate,
            "decoder": "whisper native (SOURCE CONTROL, not our pipeline)",
            "wer": gate_wer, "edits": edits, "reference_words": words,
            "n": len(per_clip), "elapsed_s": round(time.time() - t0, 1),
            "rows": per_clip}, indent=2))
        print(f"  {gate}: Whisper-only WER {100*gate_wer:.3f}%  "
              f"({edits}/{words} words)", flush=True)

    # pair against whatever adapter results are already present
    print("\n=== ADAPTER PENALTY (ours minus Whisper, identical clips) ===")
    import glob
    for gate, base in summary.items():
        cands = [f for f in glob.glob(str(RESULTS / f"*-{gate}.json"))
                 if "whisper-baseline" not in Path(f).name]
        if not cands:
            continue
        newest = max(cands, key=lambda f: Path(f).stat().st_mtime)
        ours = json.loads(Path(newest).read_text()).get("wer")
        if ours is None:
            continue
        print(f"  {gate:16s} whisper {100*base:6.2f}%   ours {100*ours:6.2f}%   "
              f"penalty {100*(ours-base):+6.2f}   [{Path(newest).stem}]")
    print("\nNOTE: this runs Whisper's DECODER; the adapter reads its ENCODER "
          "states. A decoder error is a warning signal, not a proven ceiling.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
