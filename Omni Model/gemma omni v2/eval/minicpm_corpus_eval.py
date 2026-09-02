#!/usr/bin/env python3
"""Score native MiniCPM-o 4.5 on the SAME clips as the owned pipeline.

Every MiniCPM number quoted so far came from different material (physical mic
turns, spoken-QA cases), so no matched WER comparison existed. This runs the
native model — PCM -> MiniCPM audio tower -> Qwen3 -> text, no adapter of ours
anywhere — over an id list and pools WER with the identical normaliser used
for the GemmaOmni and bridge numbers.

Evaluation tool only; nothing here touches the owned runtime.

    python minicpm_corpus_eval.py --ids /tmp/matched_ids.json --limit 128
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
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

LLM = Path.home() / "models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q8_0.gguf"
WORK = ROOT / "runtime_minicpm_eval"
ASR_PROMPT = ("<|audio_end|>Transcribe the audio exactly. Reply with the "
              "transcript text only.<|im_end|>\n<|im_start|>user\n")


def load_engine():
    """The in-process omni shim, simplex path (the verified one)."""
    sys.path.insert(0, str(ROOT.parent))
    shim = sorted(ROOT.parent.glob("*/native/libomni_shim.dylib"))
    if not shim:
        raise SystemExit("libomni_shim.dylib not built")
    lib = ctypes.CDLL(str(shim[0]))
    lib.omni_c_init.restype = ctypes.c_void_p
    lib.omni_c_init.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.c_char_p]
    for fn, res, args in (
        ("omni_c_stream_prefill", ctypes.c_int,
         [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]),
        ("omni_c_stream_decode", ctypes.c_int,
         [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]),
        ("omni_c_pop_text", ctypes.c_int,
         [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]),
        ("omni_c_set_language", None, [ctypes.c_void_p, ctypes.c_char_p]),
        ("omni_c_set_system_prompt", None, [ctypes.c_void_p, ctypes.c_char_p]),
        ("omni_c_reset_turn", None, [ctypes.c_void_p]),
        ("omni_c_free", None, [ctypes.c_void_p]),
    ):
        f = getattr(lib, fn)
        f.restype = res
        f.argtypes = args
    WORK.mkdir(parents=True, exist_ok=True)
    ctx = lib.omni_c_init(str(LLM).encode(), 1, 1, 0, 4096, 0,
                          str(WORK).encode())
    if not ctx:
        raise SystemExit("omni_init failed")
    lib.omni_c_set_language(ctx, b"en")
    lib.omni_c_set_system_prompt(ctx, ASR_PROMPT.encode())
    return lib, ctx


def transcribe(lib, ctx, wav: Path) -> str:
    lib.omni_c_reset_turn(ctx)
    if not lib.omni_c_stream_prefill(ctx, str(wav).encode(), 0):
        return ""
    if not lib.omni_c_stream_prefill(ctx, str(wav).encode(), 1):
        return ""
    if not lib.omni_c_stream_decode(ctx, str(WORK).encode(), 0):
        return ""
    buf = ctypes.create_string_buffer(4096)
    parts = []
    while lib.omni_c_pop_text(ctx, buf, len(buf)):
        parts.append(buf.value.decode(errors="replace"))
    import re as _re
    text = " ".join(parts)
    # Strip EVERY control token before scoring. Leaving one in cost MiniCPM
    # ~3 spurious edits per clip: "<end_of_turn>" normalises to the words
    # "end of turn" and counts as three insertions against a clean reference.
    text = _re.sub(r"<\|?[a-z_]+\|?>", " ", text, flags=_re.I)
    text = _re.sub(r"\b(end[_ ]of[_ ]turn|im[_ ]end|im[_ ]start|audio[_ ]end|"
                   r"audio[_ ]start|tts[_ ]bos|tts[_ ]end)\b", " ", text,
                   flags=_re.I)
    for marker in ("assistant", "user", "<turn|>"):
        text = text.replace(marker, " ")
    return " ".join(text.split())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ids", default="/tmp/matched_ids.json")
    ap.add_argument("--split", default="devclean")
    ap.add_argument("--limit", type=int, default=128)
    args = ap.parse_args()

    want = json.loads(Path(args.ids).read_text())[: args.limit]
    rows = {json.loads(l)["id"]: json.loads(l) for l in
            (CACHE / args.split / "manifest.jsonl").read_text().splitlines()
            if l.strip()}
    clips = [rows[i] for i in want if i in rows and rows[i].get("audio")]
    print(f"MiniCPM-o 4.5 native on {len(clips)} clips "
          f"({sum(len(mas._words(r['text'])) for r in clips)} words)",
          flush=True)

    WORK.mkdir(parents=True, exist_ok=True)   # must exist BEFORE redirecting
    saved = (os.dup(1), os.dup(2))
    log = os.open(WORK / "engine.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(log, 1); os.dup2(log, 2); os.close(log)
    console = os.fdopen(saved[0], "w", buffering=1)
    try:
        lib, ctx = load_engine()
        edits = words = 0
        RECYCLE = 8   # measured: WER 20% -> 96% by clip 30 on one context
        per_clip, t0 = [], time.time()
        for i, row in enumerate(clips):
            if i and i % RECYCLE == 0:
                # Full teardown + reload. reset_turn leaves the KV cache
                # populated; accumulated context silently destroyed accuracy.
                lib.omni_c_free(ctx)
                lib, ctx = load_engine()
            started = time.time()
            hyp = transcribe(lib, ctx, Path(row["audio"]))
            ref = mas._words(row["text"])
            e = mas._word_distance(ref, mas._words(hyp))
            edits += e; words += len(ref)
            per_clip.append({"id": row["id"], "reference": row["text"],
                             "hypothesis": hyp, "edits": e,
                             "reference_words": len(ref),
                             "seconds": row.get("seconds"),
                             "latency_s": round(time.time() - started, 2)})
            if (i + 1) % 16 == 0:
                print(f"  {i+1}/{len(clips)} running "
                      f"{100.0*edits/max(1,words):.2f}%", file=console, flush=True)
        wer = 100.0 * edits / max(1, words)
        lat = sorted(c["latency_s"] for c in per_clip)
        out = {"model": "MiniCPM-o 4.5 native (Q8_0, simplex ASR prompt)",
               "clips": len(clips), "reference_words": words,
               "word_edits": edits, "wer": round(wer, 3),
               "median_latency_s": lat[len(lat)//2] if lat else None,
               "exact_utterances": sum(1 for c in per_clip if c["edits"] == 0),
               "per_clip": per_clip}
        rep = ROOT / f"minicpm_corpus_{time.strftime('%Y%m%d_%H%M%S')}.json"
        rep.write_text(json.dumps(out, indent=2))
        print(f"\nMiniCPM-o WER {wer:.3f}%  ({edits} edits / {words} words)",
              file=console, flush=True)
        print(f"median latency {out['median_latency_s']}s  "
              f"exact {out['exact_utterances']}/{len(clips)}",
              file=console, flush=True)
        print(f"sample: {per_clip[0]['hypothesis'][:100]!r}", file=console, flush=True)
        print(f"saved {rep.name}", file=console, flush=True)
    finally:
        os.dup2(saved[1], 2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
