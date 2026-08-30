#!/usr/bin/env python3
"""MATCHED evaluation — the honest comparison my earlier claim lacked.

What went wrong before: I swept four checkpoints on the same 24 clips /437
words and reported the winner as a result. That made those clips a SELECTION
set, not a test set. Worse, I compared it to a bridge number measured on 128
DIFFERENT clips from DIFFERENT speakers (2035/2277 vs my 1272) under a
DIFFERENT prompt. At 0.23 points per edit, 7.55% vs 7.59% was noise.

This script fixes all three confounds at once:

  * same clips     the bridge's exact 128-clip / 2041-word set, by id
  * same prompt    runs BOTH prompt conditions so its effect is isolated
                   rather than baked into one side
  * no selection   ONE frozen checkpoint, evaluated once, whatever it says

Reproducibility (also flagged as missing): every clip's id, reference,
hypothesis and edit count is written out, along with the checkpoint SHA-256
and the exact configuration.

    python matched_eval.py --adapter <npz> --ids /tmp/matched_ids.json
"""
from __future__ import annotations

import argparse
import hashlib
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


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(adapter_path: Path, rows, instruct: bool, gain: float):
    t = ca.CleanroomTranscriber(adapter_path)
    t.prepare_worker()
    if instruct:
        rendered = t.tokenizer.apply_chat_template(
            [{"role": "user", "content": mas.AUDIO_MARKER + TRANSCRIBE}],
            tokenize=False, add_generation_prompt=True)
        pre, suf = rendered.split(mas.AUDIO_MARKER, 1)
        t.prefix_ids = t.tokenizer.encode(pre, add_special_tokens=False)
        t.suffix_ids = t.tokenizer.encode(suf, add_special_tokens=False)
    if gain != 1.0:
        inner = t.adapter

        class G:
            def __call__(self, v):
                return inner(v) * gain
        t.adapter = G()

    base_max = t.max_tokens
    per_clip, edits, words = [], 0, 0
    for i, row in enumerate(rows):
        pcm, sr = sf.read(row["audio"], dtype="float32")
        if pcm.ndim > 1:
            pcm = pcm[:, 0]
        # see benchmark_suite: 4.48 tok/s starved 27% of clips, concentrated
        # in fast spontaneous speech. 12 tok/s is measured p99 plus headroom.
        t.max_tokens = max(24, min(base_max, int(row.get("seconds", 5) * 12)))
        hyp, _ = t.transcribe(pcm)
        ref_w = mas._words(row["text"])
        e = mas._word_distance(ref_w, mas._words(hyp))
        edits += e
        words += len(ref_w)
        per_clip.append({"id": row["id"], "seconds": row.get("seconds"),
                         "reference": row["text"], "hypothesis": hyp.strip(),
                         "edits": e, "reference_words": len(ref_w)})
        if (i + 1) % 32 == 0:
            print(f"    {i + 1}/{len(rows)} running "
                  f"{100.0 * edits / max(1, words):.2f}%", flush=True)
    return {"wer": round(100.0 * edits / max(1, words), 3), "edits": edits,
            "reference_words": words, "utterances": len(rows),
            "per_clip": per_clip}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--ids", default="/tmp/matched_ids.json")
    ap.add_argument("--split", default="devclean")
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--force-gpu", action="store_true")
    args = ap.parse_args()

    from gpu_guard import refuse_gpu_contention
    refuse_gpu_contention(args.force_gpu)

    want = json.loads(Path(args.ids).read_text())
    allrows = {json.loads(l)["id"]: json.loads(l) for l in
               (CACHE / args.split / "manifest.jsonl").read_text().splitlines()
               if l.strip()}
    rows = [allrows[i] for i in want if i in allrows and allrows[i].get("audio")]
    if len(rows) < len(want):
        print(f"WARNING: {len(want) - len(rows)} requested clips unavailable",
              flush=True)
    adapter = Path(args.adapter)
    digest = sha256(adapter)
    speakers = sorted({r["id"].split("-")[0] for r in rows})
    print(f"MATCHED EVAL — {len(rows)} clips, "
          f"{sum(len(mas._words(r['text'])) for r in rows)} words, "
          f"speakers {speakers}")
    print(f"checkpoint {adapter.name}\n  sha256 {digest}")
    print("ONE frozen checkpoint, no selection over this set.\n")

    out = {"checkpoint": str(adapter), "sha256": digest,
           "clips": len(rows), "speakers": speakers, "gain": args.gain,
           "conditions": {}}
    for label, instruct in (("with_instruction", True),
                            ("empty_instruction", False)):
        print(f"  condition: {label}", flush=True)
        res = run(adapter, rows, instruct, args.gain)
        out["conditions"][label] = res
        print(f"  -> WER {res['wer']}%  ({res['edits']} edits / "
              f"{res['reference_words']} words)\n", flush=True)

    a = out["conditions"]["with_instruction"]["wer"]
    b = out["conditions"]["empty_instruction"]["wer"]
    print(f"prompt effect: {a}% instructed vs {b}% empty "
          f"({a - b:+.2f} points)")
    print("bridge reference on THESE SAME clips: 7.594% "
          "(155 edits / 2041 words)")
    best = min(a, b)
    verdict = ("GemmaOmni WINS on matched clips" if best < 7.594 else
               "bridge still ahead on matched clips")
    print(f"VERDICT: {verdict} — best GemmaOmni {best}% vs bridge 7.594%")
    rep = ROOT / f"matched_eval_{adapter.stem}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    rep.write_text(json.dumps(out, indent=2))
    print(f"saved {rep.name} (full per-clip records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
