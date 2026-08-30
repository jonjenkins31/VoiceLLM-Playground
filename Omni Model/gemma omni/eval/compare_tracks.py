#!/usr/bin/env python3
"""Score the BRIDGE track vs the GEMMAOMNI track on the same audio.

Same EndpointedSession, same VAD, same decode settings — only the seam
differs. Reference = evaluation-only large-v3-turbo decode of the same file
(never model input). Prints a two-row table plus transcripts.

    python compare_tracks.py --audio live_room_eval_X.wav
    python compare_tracks.py --audio X.wav --cleanroom-adapter path.npz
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
sys.path.insert(0, str(ROOT))
import mlx_audio_streaming as mas                      # noqa: E402
from gemmaomni_adapter import CleanroomTranscriber     # noqa: E402


def run_track(name: str, factory, pcm: np.ndarray) -> dict:
    print(f"[{name}] loading…", flush=True)
    session = mas.EndpointedSession(factory, frame_ms=30, rms_threshold=0.015,
                                    vad_backend="silero")
    session.start()
    t0 = time.monotonic()
    for i in range(0, len(pcm) - 480, 480):
        session.push(pcm[i:i + 480])
    result = session.finish(timeout=300)
    return {"name": name, "transcript": result["transcript"],
            "turns": len(result["turns"]),
            "dropped": result["samples_dropped"],
            "wall_s": round(time.monotonic() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--bridge-adapter", type=Path, default=mas.DEFAULT_ADAPTER)
    ap.add_argument("--cleanroom-adapter", type=Path, default=None)
    ap.add_argument("--skip-bridge", action="store_true")
    args = ap.parse_args()

    pcm, sr = sf.read(str(args.audio), dtype="float32")
    if pcm.ndim > 1:
        pcm = pcm[:, 0]
    if sr != mas.SAMPLE_RATE:
        idx = np.linspace(0, len(pcm) - 1, int(len(pcm) * mas.SAMPLE_RATE / sr))
        pcm = pcm[idx.astype(int)].astype(np.float32)

    rows = []
    if not args.skip_bridge:
        rows.append(run_track(
            "bridge (MiniCPM-derived)",
            lambda: mas.MlxGemmaAudioTranscriber(
                mas.DEFAULT_MODEL, args.bridge_adapter, mas.DEFAULT_AUDIO_GGUF),
            pcm))
    rows.append(run_track(
        "GemmaOmni (stock whisper + fresh adapter)",
        lambda: CleanroomTranscriber(args.gemmaomni_adapter),
        pcm))

    print("reference decode (large-v3-turbo, evaluation-only)…", flush=True)
    from pywhispercpp.model import Model as WModel
    ref = WModel("large-v3-turbo", print_realtime=False, print_progress=False)
    ref_text = " ".join(s.text for s in ref.transcribe(pcm, language="en")).strip()
    ref_words = mas._words(ref_text)

    print(f"\nreference ({len(ref_words)} words): {ref_text[:160]}\n")
    for row in rows:
        edits = mas._word_distance(ref_words, mas._words(row["transcript"]))
        wer = 100.0 * edits / max(1, len(ref_words))
        print(f"{row['name']:<46} WER {wer:6.2f}%  edits {edits:3d}  "
              f"turns {row['turns']}  dropped {row['dropped']}  "
              f"wall {row['wall_s']}s")
        print(f"    {row['transcript'][:150]}")
    out = args.audio.with_suffix("").name
    report = ROOT / f"compare_{out}_{time.strftime('%H%M%S')}.json"
    report.write_text(json.dumps({"reference": ref_text, "tracks": rows},
                                 indent=2))
    print(f"\nsaved {report.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
