#!/usr/bin/env python3
"""WER-sweep distilled checkpoints, and settle the output-scale convention.

Two things this exists to catch:

1. **Non-monotonic checkpoints.** A parallel effort measured 1500 -> 106%,
   3000 -> 22.4%, 4500 -> 16.3%, 5000 -> 17.9%, 6000 -> 17.3% WER. Taking the
   last checkpoint would have been a 1-point mistake and taking step 1500 a
   catastrophic one. Sweep, do not assume.

2. **Scale convention.** The runtime divides adapter output by sqrt(2560)
   because a CE-trained adapter emits un-scaled vectors. A DISTILLED adapter
   regresses onto teacher embeddings that already carry the right scale, so
   the same division makes the audio ~50x too quiet. `--scale both` measures
   it instead of arguing about it.

    python sweep_checkpoints.py --pattern 'adapter_distill_v1*' --limit 24
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
from paths import CACHE, CHECKPOINTS  # noqa: E402
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT))
import mlx_audio_streaming as mas                       # noqa: E402
import gemmaomni_adapter as ca                          # noqa: E402

OUT_DIR = CHECKPOINTS


TRANSCRIBE = ("\n\nTranscribe the audio exactly. Reply with the transcript "
              "text only — no preamble, no corrections, no commentary.")


def evaluate(adapter_path: Path, rows, model_path: Path | None,
             raw_scale: bool, instruct: bool = True, gain: float = 1.0) -> dict:
    """WER for one checkpoint. raw_scale=True skips the /sqrt(2560) division.

    instruct=True adds a transcription task to the prompt. The runtime's
    default user turn is the bare audio marker — no task at all. A CE-trained
    adapter baked the task into its weights; a DISTILLED adapter only matches
    embeddings, so without an instruction the model volunteers commentary
    ("The correct version of the sentence is:...") which wrecks WER while the
    transcript underneath is fine.
    """
    import soundfile as sf

    t = ca.CleanroomTranscriber(adapter_path, model_path=model_path)
    t.prepare_worker()
    base_max = t.max_tokens
    if instruct:
        rendered = t.tokenizer.apply_chat_template(
            [{"role": "user", "content": mas.AUDIO_MARKER + TRANSCRIBE}],
            tokenize=False, add_generation_prompt=True)
        pre, suf = rendered.split(mas.AUDIO_MARKER, 1)
        t.prefix_ids = t.tokenizer.encode(pre, add_special_tokens=False)
        t.suffix_ids = t.tokenizer.encode(suf, add_special_tokens=False)
    if raw_scale or gain != 1.0:
        # raw_scale neutralises the runtime's /sqrt(2560); `gain` corrects a
        # systematic magnitude gap. Measured: student output norm 76.7 vs
        # teacher 116.6 (x1.52). smooth-L1 is linear past |d|=1, so a large
        # magnitude miss earns the same gradient as a small one and the gap
        # never closes on its own — worth testing as a free inference-time fix.
        inner = t.adapter
        mult = (math.sqrt(ca.OUT_DIM) if raw_scale else 1.0) * gain

        class Scaled:
            def __call__(self, values):
                return inner(values) * mult
        t.adapter = Scaled()

    edits = words = 0
    empties = 0
    first = ""
    for i, row in enumerate(rows):
        pcm, _ = sf.read(row["audio"], dtype="float32")
        if pcm.ndim > 1:
            pcm = pcm[:, 0]
        # Budget from clip duration, not a constant: a fixed cap silently
        # truncates long clips and makes the score depend on the cap. ~2.8
        # words/s with 1.6x headroom, floor 8, matching the parallel effort.
        t.max_tokens = max(8, min(base_max,
                                  int(row.get("seconds", 5) * 2.8 * 1.6)))
        try:
            text, _ = t.transcribe(pcm)
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}
        if not text.strip():
            empties += 1
        if i == 0:
            first = text[:110]
        ref = mas._words(row["text"])
        edits += mas._word_distance(ref, mas._words(text))
        words += len(ref)
    return {"wer": round(100.0 * edits / max(1, words), 2),
            "edits": edits, "words": words, "empty": empties, "sample": first}


# ── GPU contention guard ────────────────────────────────────────────────────
OTHER_REPO_JOBS = ("stock_whisper_gemma.py", "prepare_paired_audio.py",
                   "omni.py --bench", "training/run.sh", "research/sweep.sh",
                   # added after a 7GB bench.py run went undetected and would
                   # have had its timings corrupted by a concurrent start
                   "dev/benchmark/bench.py", "bench.py", "research/wer_corpus.py",
                   "jaeger_agent_omni.live", "jaeger_agent_omni.omni")


def refuse_gpu_contention(force: bool = False) -> None:
    """Refuse to start while the parallel effort holds the GPU.

    Concurrent Metal work does not just slow things down, it corrupts
    measurements: they recorded a 635 ms pipeline reading 48,514 ms. Their
    trainer already scans for OUR job names; this is the reciprocal check so
    neither side has to remember. Override with --force-gpu.
    """
    import os
    import re
    import subprocess
    try:
        ps = subprocess.run(["ps", "-Ao", "pid=,ppid=,command="],
                            capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return
    mine = {os.getpid(), os.getppid()}
    hits = set()
    for line in ps.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        pid, ppid, cmd = parts
        # Skip our own process tree: this function's source lists the job
        # names, so a heredoc or -c invocation carrying it would match itself.
        if int(pid) in mine or int(ppid) in mine:
            continue
        if "refuse_gpu_contention" in cmd or "OTHER_REPO_JOBS" in cmd:
            continue
        # Must be a real interpreter invocation. A bare substring match hit
        # the other agent's IDE process, whose command line carried these job
        # names as pasted prompt TEXT — blocking legitimate work twice.
        if not re.match(r"^(\S*python[0-9.]*|/bin/bash|bash)\s", cmd):
            continue
        for job in OTHER_REPO_JOBS:
            if job in cmd:
                hits.add(job)
    hits = sorted(hits)
    if hits and not force:
        raise SystemExit(
            f"REFUSING to start: the parallel effort appears to be running "
            f"({', '.join(hits)}). Concurrent Metal work corrupts timing and "
            f"WER measurements on this machine. Wait, or pass --force-gpu.")
    if hits:
        print(f"WARNING: running alongside {', '.join(hits)} — timings and "
              f"WER from this run are not comparable", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pattern", default="adapter_distill_v1*.npz")
    ap.add_argument("--split", default="devclean")
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--ids-from", default=None,
                    help="JSON report containing rows[].id; evaluate those "
                         "exact IDs in report order")
    ap.add_argument("--model", default=None,
                    help="Gemma export; default runtime 4-bit")
    ap.add_argument("--scale", choices=("divided", "raw", "both"),
                    default="both")
    ap.add_argument("--gains", type=float, nargs="*", default=[1.0],
                    help="output magnitude multipliers to test, e.g. 1.0 1.5")
    ap.add_argument("--no-instruct", action="store_true",
                    help="omit the transcription instruction (bare audio)")
    ap.add_argument("--force-gpu", action="store_true",
                    help="run even if the parallel effort holds the GPU")
    args = ap.parse_args()
    refuse_gpu_contention(args.force_gpu)

    rows = [json.loads(l) for l in
            (CACHE / args.split / "manifest.jsonl").read_text().splitlines()
            if l.strip()]
    rows = [r for r in rows if r.get("audio")]
    if args.ids_from:
        report = json.loads(Path(args.ids_from).read_text())
        wanted = [str(row["id"]) for row in report["rows"]]
        by_id = {str(row["id"]): row for row in rows}
        missing = [item_id for item_id in wanted if item_id not in by_id]
        if missing:
            raise SystemExit(f"{len(missing)} requested IDs absent from "
                             f"{args.split}: {missing[:3]}")
        rows = [by_id[item_id] for item_id in wanted]
    rows = rows[: args.limit]
    if not rows:
        raise SystemExit("no audio rows; precompute with --save-audio")
    ckpts = sorted(OUT_DIR.glob(args.pattern))
    if not ckpts:
        raise SystemExit(f"no checkpoints matching {args.pattern} in {OUT_DIR}")
    model_path = Path(args.model) if args.model else None
    modes = (("divided", False), ("raw", True)) if args.scale == "both" \
        else ((args.scale, args.scale == "raw"),)

    print(f"{len(ckpts)} checkpoints x {len(modes)} scale mode(s) on "
          f"{len(rows)} clips ({sum(len(mas._words(r['text'])) for r in rows)} "
          f"words)\n", flush=True)
    results = []
    for ck in ckpts:
        for name, raw in modes:
            started = time.time()
            for gain in args.gains:
                out = evaluate(ck, rows, model_path, raw,
                               not args.no_instruct, gain)
                out["gain"] = gain
                break_after = None
                out.update({"checkpoint": ck.name, "scale": name,
                            "seconds": round(time.time() - started, 1)})
                results.append(out)
                if "error" in out:
                    print(f"  {ck.name:<38} {name:<8} gain {gain:4.2f} "
                          f"ERROR {out['error'][:50]}", flush=True)
                else:
                    print(f"  {ck.name:<38} {name:<8} gain {gain:4.2f} "
                          f"WER {out['wer']:7.2f}%  empty {out['empty']:2d}",
                          flush=True)
                    print(f"      {out['sample']!r}", flush=True)
                started = time.time()
    ok = [r for r in results if "error" not in r]
    if ok:
        best = min(ok, key=lambda r: r["wer"])
        print(f"\nBEST: {best['checkpoint']} ({best['scale']} scale) "
              f"-> {best['wer']}% WER")
    report = ROOT / f"sweep_{time.strftime('%Y%m%d_%H%M%S')}.json"
    report.write_text(json.dumps(results, indent=2))
    print(f"saved {report.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
