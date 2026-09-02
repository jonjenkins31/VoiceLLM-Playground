"""File benchmark and word-error-rate example for pywhispercpp.

Purpose:
    Transcribe a known audio file, time the transcription, compare it against
    a reference transcript when available, and save the generated transcript.
    This is a simple benchmark harness for checking model speed and quality.

How to use:
    1. Edit AUDIO_FILE, REFERENCE_FILE, MODEL, and OUTPUT_FILE below.
    2. Press the IDE play button, or run: python pywhispercpp_examples/benchmark.py
    3. Review elapsed time and optional WER in the terminal.

Best for:
    Comparing model sizes, checking regressions, benchmarking sample audio,
    and measuring quality with word error rate.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

from jiwer import wer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pywhispercpp_examples.common import build_model, segments_lines, segments_text


# Edit these settings, then press the IDE play button.
AUDIO_FILE = Path("samples/jfk_moon_full.wav")
REFERENCE_FILE = Path("samples/jfk_moon_full.txt")
MODEL = "base.en"
LANGUAGE = "en"
THREADS = None
OUTPUT_FILE = Path("outputs/jfk_moon_full__baseen_pywhispercpp.txt")


def clean_transcript(text: str) -> str:
    text = re.sub(r"\[.*?\]|\(.*?\)", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text.lower().strip()


def main() -> None:
    model = build_model(MODEL, language=LANGUAGE, n_threads=THREADS)

    start = time.perf_counter()
    segments = model.transcribe(str(AUDIO_FILE))
    elapsed = time.perf_counter() - start
    transcript = segments_text(segments)

    print(transcript)
    print("\nBenchmark")
    print(f"model: {MODEL}")
    print(f"audio: {AUDIO_FILE}")
    print(f"elapsed_seconds: {elapsed:.2f}")

    if REFERENCE_FILE:
        reference = REFERENCE_FILE.read_text(encoding="utf-8")
        error = wer(clean_transcript(reference), clean_transcript(transcript)) * 100
        print(f"word_error_rate: {error:.2f}%")

    if OUTPUT_FILE:
        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_FILE.write_text(segments_lines(segments) + "\n", encoding="utf-8")
        print(f"wrote {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
