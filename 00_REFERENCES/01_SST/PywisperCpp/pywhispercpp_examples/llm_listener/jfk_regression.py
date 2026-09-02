"""Regression harness: replay the JFK moon speech through the sentence pipeline.

Answers the question a live test cannot answer repeatably: **during long
continuous speech, does every sentence get committed, in order, exactly once?**
The failure this guards against is real — the first version of the pipeline
slid old audio off a full buffer, which shifted sentence indices and silently
dropped sentences during exactly this kind of long-form speech.

    python jfk_regression.py                     # first 150s, medium.en
    python jfk_regression.py --seconds 0         # the whole 17.8-minute speech
    python jfk_regression.py --model base.en --seconds 300

No microphone: audio is fed straight into the listener's queue in BLOCK_MS
chunks and decode passes run on a simulated clock, so it exercises the exact
drain -> decode -> commit -> trim path the live app runs, minus sounddevice.

Scoring is against an ORACLE: the same model transcribing the same audio slice
in one offline pass. That isolates the pipeline — using the shipped reference
transcript would mix Whisper's accuracy into the score; the oracle asks only
"did the streaming commit logic lose or duplicate anything the model heard?"
The shipped transcript is reported as a secondary sanity number.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "production"))

import numpy as np
import soundfile as sf

import always_listening_sentence_pipeline as pipeline

SAMPLES = Path(__file__).resolve().parents[1].parent / "samples"
WAV = SAMPLES / "jfk_moon_full.wav"
REFERENCE = SAMPLES / "jfk_moon_full__mediumen_transcript.txt"


# "12" vs "twelve" is the same spoken word rendered differently by windowed vs
# full-context decoding — formatting variance, not pipeline loss. Normalising it
# keeps the score measuring what the harness exists to measure: did the commit
# logic lose or duplicate speech. Genuine word differences still count.
_NUM = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
        "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
        "10": "ten", "11": "eleven", "12": "twelve", "13": "thirteen",
        "14": "fourteen", "15": "fifteen", "16": "sixteen", "17": "seventeen",
        "18": "eighteen", "19": "nineteen", "20": "twenty", "30": "thirty",
        "40": "forty", "50": "fifty", "60": "sixty", "70": "seventy",
        "80": "eighty", "90": "ninety", "100": "hundred", "1000": "thousand"}


# Whisper renders crowd noise as "(Applause)" etc. The pipeline rightly never
# commits these; counting them as lost SPEECH would penalise correct behaviour.
_NON_SPEECH = {"applause", "laughter", "music", "cheering"}


def norm_words(text: str) -> list[str]:
    return [_NUM.get(w, w) for w in re.findall(r"[a-z0-9']+", text.lower())
            if w not in _NON_SPEECH]


def coverage(committed: str, truth: str) -> dict:
    """How much of the truth made it into the committed output, in order."""
    a, b = norm_words(truth), norm_words(committed)
    sm = SequenceMatcher(None, a, b, autojunk=False)
    matched = sum(m.size for m in sm.get_matching_blocks())
    dup_words = max(0, len(b) - matched)
    return {
        "truth_words": len(a),
        "committed_words": len(b),
        "matched_words": matched,
        "coverage": matched / len(a) if a else 0.0,       # lost words hurt this
        "duplication": dup_words / len(b) if b else 0.0,  # repeats hurt this
        "ratio": sm.ratio(),
    }


class _NoUI:
    """Stands in for VoiceUI: the harness has no display."""
    def __getattr__(self, name):
        return lambda *a, **k: None


def run(seconds: float, model: str, decode_every: float,
        show_diff: bool = False) -> int:
    audio, sr = sf.read(WAV, dtype="float32")
    if seconds > 0:
        audio = audio[: int(seconds * sr)]
    total_s = len(audio) / sr
    print(f"audio: {WAV.name}, {total_s:.0f}s @ {sr}Hz   model: {model}   "
          f"decode every {decode_every:.1f}s (simulated)")

    pipeline.MODEL = model
    listener = pipeline.SentenceStabilityListener()
    listener.ui = _NoUI()
    listener.energy_threshold = 0.005     # known-clean recording; no room gate
    listener.engine.debug = []            # record trim/strip decisions
    assert sr == listener.sample_rate, f"expected {listener.sample_rate}Hz"

    block = listener.block_size
    per_tick = max(1, int(decode_every * sr / block))
    t0 = time.perf_counter()
    decode_count = 0
    lag_series: list[float] = []
    pos = 0
    while pos < len(audio):
        for _ in range(per_tick):
            if pos >= len(audio):
                break
            chunk = audio[pos:pos + block]
            listener.audio_queue.put(chunk.reshape(-1, 1))
            pos += block
        listener.drain_audio()
        listener.last_activity = time.monotonic()   # continuous speech
        listener.decode_pass()
        decode_count += 1
        # Mirror the app's catch-up cadence when the buffer backs up.
        catchup = 0
        while (listener.engine.undecoded_seconds >= 1.0
               and listener.engine.buffer_seconds > 6.0 and catchup < 4):
            listener.decode_pass()
            decode_count += 1
            catchup += 1
        lag_series.append(listener.engine.buffer_seconds)
        if listener.engine.over_cap():
            listener.cap_rollover()
        done_s = pos / sr
        print(f"\r  {done_s:6.0f}/{total_s:.0f}s   decodes {decode_count}   "
              f"committed {len(listener.committed)}   "
              f"buffer {listener.engine.buffer_seconds:4.1f}s ", end="", flush=True)
    listener.end_turn()
    wall = time.perf_counter() - t0
    lag_sorted = sorted(lag_series[5:]) or [0.0]     # skip warm-up ticks
    lag_med = lag_sorted[len(lag_sorted) // 2]
    lag_p90 = lag_sorted[int(len(lag_sorted) * 0.9)]
    print(f"\n  replay done in {wall:.0f}s wall "
          f"({total_s / wall:.1f}x realtime), "
          f"{len(listener.committed)} sentences committed")
    print(f"  behind-live lag: median {lag_med:.1f}s, p90 {lag_p90:.1f}s "
          f"(uncommitted audio in the window — how far commits trail speech)")
    if total_s / wall < 1.2:
        print("  WARNING: barely faster than realtime — this machine would "
              "fall behind a live stream")

    committed = " ".join(listener.committed)

    print("\n── vs ORACLE (same model, one offline pass over the same audio)")
    oracle = " ".join(s.text for s in listener.model.transcribe(
        audio, language="en")).strip()
    o = coverage(committed, oracle)
    print(f"  coverage    {o['coverage']*100:5.1f}%   "
          f"(words the model heard that reached a commit)")
    print(f"  duplication {o['duplication']*100:5.1f}%   "
          f"(committed words with no counterpart — repeats)")
    print(f"  order ratio {o['ratio']*100:5.1f}%")

    # Keep the artifacts so comparisons can be re-scored without re-decoding.
    out_dir = Path("/tmp/jfk_artifacts")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "streaming_committed.txt").write_text(committed)
    (out_dir / "file_oracle.txt").write_text(oracle)

    if REFERENCE.exists():
        ref = REFERENCE.read_text()
        if seconds > 0:
            # Rough proportional slice — secondary sanity number only.
            ref = ref[: int(len(ref) * min(1.0, total_s / 1067.9))]
        r_stream = coverage(committed, ref)
        r_file = coverage(oracle, ref)
        print("── vs shipped reference transcript: STREAMING vs FILE method")
        print("   (file = one offline pass over the whole recording — the")
        print("    accuracy ceiling; what file_transcription examples do)")
        print(f"  file (offline, whole recording)   coverage {r_file['coverage']*100:5.1f}%")
        print(f"  streaming (this pipeline, live)   coverage {r_stream['coverage']*100:5.1f}%")
        gap = (r_file["coverage"] - r_stream["coverage"]) * 100
        print(f"  cost of streaming                 {gap:+5.1f} points")

    if show_diff and listener.engine.debug is not None:
        print("\n── boundary decisions (trim / residue-strip)")
        for d in listener.engine.debug:
            if d.get("ev") == "trim":
                print(f"  TRIM  cut {d.get('cut_s', 0):5.2f}s  "
                      f"ledger_left=[{d.get('ledger_left', '')}]  "
                      f"…{d.get('committed', '')[-46:]}")
    if show_diff:
        print("\n── where the differences are (oracle vs committed)")
        a, b = norm_words(oracle), norm_words(committed)
        sm = SequenceMatcher(None, a, b, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            lost = " ".join(a[i1:i2])
            extra = " ".join(b[j1:j2])
            ctx = " ".join(a[max(0, i1 - 4):i1])
            if tag in ("delete", "replace") and lost:
                print(f"  MISSING after '…{ctx}':  [{lost}]"
                      + (f"  → got [{extra}]" if extra else ""))
            elif tag == "insert" and extra:
                print(f"  EXTRA   after '…{ctx}':  [{extra}]")

    # Tightened after the edge-guard work landed 99% coverage. The remaining
    # ~1% is windowed-vs-full-context decode variance (man/men, a swallowed
    # leading conjunction) — the plateau for a streaming decoder, not loss.
    ok = o["coverage"] >= 0.96 and o["duplication"] <= 0.04
    print(f"\n{'PASS' if ok else 'FAIL'}: pipeline "
          f"{'kept' if ok else 'LOST or DUPLICATED'} the speech "
          f"(thresholds: coverage ≥96%, duplication ≤4%)")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seconds", type=float, default=150.0,
                    help="how much of the speech to replay; 0 = all 17.8 min")
    ap.add_argument("--model", default="medium.en")
    ap.add_argument("--decode-every", type=float, default=2.0,
                    help="simulated seconds between decode passes")
    ap.add_argument("--diff", action="store_true",
                    help="show exactly which words were lost or duplicated")
    a = ap.parse_args()
    return run(a.seconds, a.model, a.decode_every, show_diff=a.diff)


if __name__ == "__main__":
    raise SystemExit(main())
