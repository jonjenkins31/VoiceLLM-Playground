#!/usr/bin/env python3
"""Measure where the audio-in latency actually goes, stage by stage.

Optimising before measuring is how you spend a day speeding up a stage that
was 3% of the budget. The pipeline has four stages and only one can dominate:

    1 encode     PCM -> mel -> Whisper encoder states  (GPU, 300M params)
    2 adapt      states -> Gemma embeddings (ours)     (GPU, 41M params)
    3 prefill    embeddings -> Gemma KV + first token  (GPU, 4B params)

Only stages 1-2 are measured here; prefill/decode belong to Gemma and are
unchanged by anything we own.

Reported per stage: median and p90 wall time, plus the real-time factor. RTF
is the number that decides whether streaming is possible at all — RTF < 1
means the stage keeps up with audio arriving live; RTF > 1 means it falls
behind and latency grows without bound.

Two modes matter and they are different questions:

    --mode batch      whole utterance at once (throughput; what WER used)
    --mode streaming  320 ms chunks as they arrive (what a live turn feels)

For streaming the headline number is not total time — it is the delay between
the user going quiet and the first token appearing, since that is the pause a
human actually hears.

    python latency_bench.py --clips 24 --mode both
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
from paths import CACHE, CHECKPOINTS  # noqa: E402
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT))

CHUNK_S = 0.32          # 320 ms: 8 pooled frames, a common streaming quantum


def pct(values, p):
    return float(np.percentile(values, p)) if values else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clips", type=int, default=24)
    ap.add_argument("--split", default="devclean")
    ap.add_argument("--adapter",
                    default=str(Path(__file__).resolve().parent / "checkpoints/adapter_bargein.npz"))
    ap.add_argument("--mode", default="both",
                    choices=["batch", "streaming", "both"])
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--force-gpu", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from gpu_guard import refuse_gpu_contention
    refuse_gpu_contention(args.force_gpu)

    import mlx.core as mx
    import torch
    import gemmaomni_adapter as ca

    rows = [json.loads(l) for l in
            (CACHE / args.split / "manifest.jsonl").read_text().splitlines()
            if l.strip()]
    rows = [r for r in rows if r.get("audio")][: args.clips + args.warmup]
    if not rows:
        raise SystemExit("no clips with audio")

    import soundfile as sf
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print("loading stock whisper-medium encoder + adapter", flush=True)
    # the PRODUCTION front end, not a re-implementation: it already trims the
    # mel to the true length and slices positional embeddings, so measuring a
    # naive 30 s-padded encode would overstate latency several-fold.
    front = ca.StockWhisperFrontEnd(device=dev)

    from streaming_adapter import build_streaming_adapter
    with np.load(args.adapter, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    hidden = int(arrays.get("hidden", [2048])[0])
    adapter = build_streaming_adapter(hidden, arrays=arrays, causal=True)

    def stage_times(pcm):
        """One clip through encode -> adapt, timed per stage.

        mel+encode are fused because the production front end does them in one
        call; splitting them would mean re-implementing it and measuring code
        that never runs.
        """
        t = {}
        t0 = time.perf_counter()
        arr = front(pcm)                      # mel + whisper encoder, fp16 MPS
        t["encode"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        emb = adapter(mx.array(arr))
        mx.eval(emb)
        t["adapt"] = time.perf_counter() - t0
        return t, emb

    results = {}
    for w in rows[: args.warmup]:                    # warm kernels, don't score
        stage_times(sf.read(w["audio"], dtype="float32")[0])
    clips = rows[args.warmup:]

    if args.mode in ("batch", "both"):
        per = {k: [] for k in ("encode", "adapt")}
        secs = []
        for r in clips:
            pcm = sf.read(r["audio"], dtype="float32")[0]
            t, _ = stage_times(pcm)
            for k in per:
                per[k].append(t[k])
            secs.append(len(pcm) / 16000)
        total = [sum(per[k][i] for k in per) for i in range(len(secs))]
        audio_s = float(np.sum(secs))
        results["batch"] = {
            "clips": len(clips), "audio_seconds": round(audio_s, 1),
            "stages": {k: {"median_ms": round(1000 * np.median(v), 1),
                           "p90_ms": round(1000 * pct(v, 90), 1),
                           "share_pct": round(100 * sum(v) / sum(total), 1)}
                       for k, v in per.items()},
            "total_median_ms": round(1000 * float(np.median(total)), 1),
            "rtf": round(float(sum(total) / audio_s), 4),
        }
        b = results["batch"]
        print(f"\nBATCH  {b['clips']} clips / {b['audio_seconds']}s audio")
        for k, v in b["stages"].items():
            print(f"  {k:8s} {v['median_ms']:8.1f} ms median   "
                  f"p90 {v['p90_ms']:7.1f}   {v['share_pct']:5.1f}% of time")
        print(f"  {'TOTAL':8s} {b['total_median_ms']:8.1f} ms median   "
              f"RTF {b['rtf']:.4f}  "
              f"({1/b['rtf']:.0f}x faster than real time)")

    if args.mode in ("streaming", "both"):
        # What a live turn costs: process 320 ms chunks as they arrive, then
        # measure the tail — the work still owed when the user stops talking.
        chunk_ms, tails = [], []
        for r in clips[: min(12, len(clips))]:
            pcm = sf.read(r["audio"], dtype="float32")[0]
            step = int(16000 * CHUNK_S)
            acc = []
            for i in range(0, len(pcm), step):
                acc.append(pcm[i:i + step])
                t0 = time.perf_counter()
                t, _ = stage_times(np.concatenate(acc))
                chunk_ms.append(1000 * (time.perf_counter() - t0))
            tails.append(chunk_ms[-1])       # cost of the final chunk = the tail
        results["streaming"] = {
            "chunk_seconds": CHUNK_S,
            "per_chunk_median_ms": round(float(np.median(chunk_ms)), 1),
            "per_chunk_p90_ms": round(pct(chunk_ms, 90), 1),
            "tail_after_speech_median_ms": round(float(np.median(tails)), 1),
            "keeps_up": bool(np.median(chunk_ms) < CHUNK_S * 1000),
        }
        s = results["streaming"]
        print(f"\nSTREAMING  {CHUNK_S*1000:.0f} ms chunks, recompute-per-chunk")
        print(f"  per chunk    {s['per_chunk_median_ms']:8.1f} ms median   "
              f"p90 {s['per_chunk_p90_ms']:.1f}")
        print(f"  budget       {CHUNK_S*1000:8.1f} ms  -> "
              f"{'KEEPS UP' if s['keeps_up'] else 'FALLS BEHIND'}")
        print(f"  tail (delay heard after user stops) "
              f"{s['tail_after_speech_median_ms']:.1f} ms")

    out = Path(args.out or ROOT /
               f"latency_{time.strftime('%Y%m%d_%H%M%S')}.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"\nsaved {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
