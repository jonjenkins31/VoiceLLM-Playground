#!/usr/bin/env python3
"""Record the real room, then count how many times the agent WOULD have spoken.

This is the test the automated suite structurally cannot do. Everything else in
this folder is source analysis, unit tests, or synthesised audio; none of it
touches a speaker, a room, or a microphone. The single question that decides
whether the thing is usable in a shared space — "does it answer the
television?" — can only be answered acoustically.

Play two people talking (a podcast, a TV show, a recording) and let this run.
Nobody says the wake phrase. Every reply it would have produced is a FALSE
WAKE, and the target is zero.

It runs the real pipeline: Silero VAD at the shipped thresholds, the real
endpointer, the real STT, and the real wake gate. It only stops short of
calling the LLM — there is nothing to learn from generating text for speech
that should have been ignored.

    python tests/room_suppression_test.py --seconds 120
    python tests/room_suppression_test.py --seconds 120 --keep-wav room.wav

Interpreting the result:

    0 replies              suppression works in THIS room at THIS volume
    1-2 replies            marginal; raise WAKE_MATCH_THRESHOLD toward 0.85
    many replies           the gate is not doing its job — report the
                           transcripts, they say which layer failed
"""
from __future__ import annotations

import argparse
import queue
import sys
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from voice_companion_sequential_halfduplex import (  # noqa: E402
    FRAME_MS, SAMPLE_RATE, SILERO_CLOSE_P, SILERO_OPEN_P, STT_MODEL,
    SileroVad, _match_wake, is_non_speech, looks_complete,
    HARD_MAX_SPEECH_MS)

FRAME = SAMPLE_RATE * FRAME_MS // 1000


def record(seconds: float) -> np.ndarray:
    """Capture the room exactly as the app would."""
    q: queue.Queue = queue.Queue()

    def cb(indata, frames, t, status):
        q.put(indata[:, 0].copy())

    chunks: list[np.ndarray] = []
    print(f"recording {seconds:.0f}s — play the two-person audio now\n", flush=True)
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                        blocksize=FRAME, callback=cb):
        t0 = time.time()
        last = 0
        while time.time() - t0 < seconds:
            try:
                chunks.append(q.get(timeout=0.5))
            except queue.Empty:
                continue
            elapsed = int(time.time() - t0)
            if elapsed != last and elapsed % 10 == 0:
                last = elapsed
                rms = float(np.sqrt(np.mean(np.square(chunks[-1]))))
                print(f"  {elapsed:3d}s   level {rms:.4f}", flush=True)
    return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)


def segment(pcm: np.ndarray, silence_ms: float = 1800.0,
            min_speech_ms: float = 400.0, hard_max_ms: float = 0.0):
    """Split into turns with the shipped VAD, hysteresis, AND the hard cap.

    Without the cap this understates the test: continuous conversation never
    opens an 1800 ms gap, so 120 s of two people talking became ONE turn and
    the wake gate was exercised exactly once. The real app cuts at
    HARD_MAX_SPEECH_MS, so a long stretch of room speech hits the gate many
    times — which is the number that matters for a false-wake rate.
    """
    vad = SileroVad()
    hang = max(1, int(silence_ms / FRAME_MS))
    minb = max(1, int(min_speech_ms / FRAME_MS))
    turns, cur = [], []
    in_speech = False
    voiced_n = silent_n = 0
    hard_blocks = int(hard_max_ms / FRAME_MS) if hard_max_ms else 0
    for i in range(0, len(pcm) - FRAME, FRAME):
        f = pcm[i:i + FRAME]
        p = vad.probability(f)
        bar = SILERO_CLOSE_P if in_speech else SILERO_OPEN_P
        if p >= bar:
            if not in_speech:
                in_speech, voiced_n, silent_n, cur = True, 0, 0, []
            cur.append(f)
            voiced_n += 1
            silent_n = 0
        elif in_speech:
            cur.append(f)
            silent_n += 1
            if voiced_n >= minb and silent_n >= hang:
                turns.append(np.concatenate(cur))
                in_speech = False
        if in_speech and hard_blocks and len(cur) >= hard_blocks:
            turns.append(np.concatenate(cur))
            in_speech, cur, voiced_n, silent_n = False, [], 0, 0
    if in_speech and voiced_n >= minb:
        turns.append(np.concatenate(cur))
    return turns


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--keep-wav", type=Path, default=None)
    ap.add_argument("--wav", type=Path, default=None,
                    help="score an existing recording instead of the mic")
    args = ap.parse_args()

    if args.wav:
        pcm, sr = sf.read(args.wav, dtype="float32")
        if pcm.ndim > 1:
            pcm = pcm[:, 0]
        if sr != SAMPLE_RATE:
            idx = np.linspace(0, len(pcm) - 1, int(len(pcm) * SAMPLE_RATE / sr))
            pcm = pcm[idx.astype(int)].astype(np.float32)
        print(f"scoring {args.wav} ({len(pcm)/SAMPLE_RATE:.0f}s)")
    else:
        pcm = record(args.seconds)
        if args.keep_wav:
            sf.write(args.keep_wav, pcm, SAMPLE_RATE)
            print(f"\nsaved {args.keep_wav}")

    dur = len(pcm) / SAMPLE_RATE
    print(f"\ncaptured {dur:.0f}s, peak {np.abs(pcm).max():.3f}")
    if np.abs(pcm).max() < 0.01:
        print("  the recording is nearly silent — check the input device")
        return 1

    turns = segment(pcm, hard_max_ms=HARD_MAX_SPEECH_MS)
    print(f"VAD found {len(turns)} speech turns "
          f"({sum(len(t) for t in turns)/SAMPLE_RATE:.0f}s of speech)\n")

    from pywhispercpp.model import Model
    print(f"transcribing with {STT_MODEL}…\n", flush=True)
    stt = Model(STT_MODEL, print_realtime=False, print_progress=False)

    would_reply, ignored, env = 0, 0, 0
    for i, t in enumerate(turns, 1):
        text = " ".join(s.text for s in stt.transcribe(t, language="en")).strip()
        if not text:
            continue
        if is_non_speech(text):
            env += 1
            print(f"  {i:3d}  ENVIRONMENT  {text[:60]!r}")
            continue
        hit = _match_wake(text)
        if hit is None:
            ignored += 1
            print(f"  {i:3d}  ignored      {text[:60]!r}")
        else:
            would_reply += 1
            print(f"  {i:3d}  *** WOULD REPLY ***  wake={hit[0]!r}  {text[:48]!r}")

    print(f"\n{'='*66}")
    print(f"  turns heard        {len(turns)}")
    print(f"  environment        {env}")
    print(f"  ignored (no wake)  {ignored}")
    print(f"  WOULD HAVE SPOKEN  {would_reply}")
    print(f"{'='*66}")
    if would_reply == 0:
        print("\nPASS — nothing in this room woke it. Suppression works here.")
    else:
        print(f"\nFAIL — {would_reply} false wake(s). The transcripts above show "
              f"which\nutterance did it; raise WAKE_MATCH_THRESHOLD or trim the "
              f"name roster.")
    return 0 if would_reply == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
