#!/usr/bin/env python3
"""Compare pywhispercpp and Faster-Whisper on the same audio sample.

Purpose:
    Benchmark both STT backends on one fixed clip and report elapsed time,
    realtime factor, approximate transcript tokens/second, and optional WER.

How to use:
    Edit the play-button settings below, then run this file.
"""

from __future__ import annotations

import re
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path

from jiwer import wer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "PywisperCpp"))

from faster_whisper_examples.common import (
    build_model,
    segments_lines,
    segments_text,
    transcribe_batched_segments,
    transcribe_segments,
)
from pywhispercpp_examples.common import build_model as build_pywhispercpp_model
from pywhispercpp_examples.common import segments_text as pywhispercpp_segments_text


# Play-button settings.
AUDIO_FILE = Path("PywisperCpp/samples/jfk_moon_full.wav")
REFERENCE_FILE = Path("PywisperCpp/samples/jfk_moon_full.txt")
OUTPUT_DIR = Path("FasterWhisper/outputs/benchmarks")

LANGUAGE = "en"

PYWHISPERCPP_MODEL = "medium.en"
PYWHISPERCPP_THREADS = None

FASTER_WHISPER_MODEL = "distil-large-v3"
FASTER_WHISPER_DEVICE = "auto"
FASTER_WHISPER_COMPUTE_TYPE = "int8_float16"
FASTER_WHISPER_USE_BATCHED = True
FASTER_WHISPER_BATCH_SIZE = 8
FASTER_WHISPER_VAD_FILTER = True


@dataclass
class BenchmarkResult:
    backend: str
    model: str
    elapsed_seconds: float
    audio_seconds: float
    approx_tokens: int
    transcript: str
    output_file: Path
    wer_percent: float | None

    @property
    def realtime_factor(self) -> float:
        if self.elapsed_seconds <= 0:
            return 0.0
        return self.audio_seconds / self.elapsed_seconds

    @property
    def approx_tokens_per_second(self) -> float:
        if self.elapsed_seconds <= 0:
            return 0.0
        return self.approx_tokens / self.elapsed_seconds


def clean_transcript(text: str) -> str:
    text = re.sub(r"\[.*?\]|\(.*?\)", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text.lower()).strip()


def approx_token_count(text: str) -> int:
    return len(re.findall(r"\b[\w']+\b", text))


def wav_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as wav:
        return wav.getnframes() / float(wav.getframerate())


def compute_wer(reference_text: str | None, transcript: str) -> float | None:
    if not reference_text:
        return None
    return wer(clean_transcript(reference_text), clean_transcript(transcript)) * 100


def run_pywhispercpp(audio_seconds: float, reference_text: str | None) -> BenchmarkResult:
    print(f"Loading pywhispercpp model: {PYWHISPERCPP_MODEL}")
    model = build_pywhispercpp_model(PYWHISPERCPP_MODEL, language=LANGUAGE, n_threads=PYWHISPERCPP_THREADS)

    start = time.perf_counter()
    segments = model.transcribe(str(AUDIO_FILE))
    elapsed = time.perf_counter() - start
    transcript = pywhispercpp_segments_text(segments)

    output_file = OUTPUT_DIR / f"{AUDIO_FILE.stem}__{PYWHISPERCPP_MODEL.replace('.', '')}_pywhispercpp.txt"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(s.text.strip() for s in segments if s.text.strip()) + "\n", encoding="utf-8")

    return BenchmarkResult(
        backend="pywhispercpp",
        model=PYWHISPERCPP_MODEL,
        elapsed_seconds=elapsed,
        audio_seconds=audio_seconds,
        approx_tokens=approx_token_count(transcript),
        transcript=transcript,
        output_file=output_file,
        wer_percent=compute_wer(reference_text, transcript),
    )


def run_faster_whisper(audio_seconds: float, reference_text: str | None) -> BenchmarkResult:
    print(
        "Loading Faster-Whisper model: "
        f"{FASTER_WHISPER_MODEL} ({FASTER_WHISPER_COMPUTE_TYPE}, batched={FASTER_WHISPER_USE_BATCHED})"
    )
    model = build_model(
        FASTER_WHISPER_MODEL,
        device=FASTER_WHISPER_DEVICE,
        compute_type=FASTER_WHISPER_COMPUTE_TYPE,
    )

    start = time.perf_counter()
    if FASTER_WHISPER_USE_BATCHED:
        segments = transcribe_batched_segments(
            model,
            AUDIO_FILE,
            language=LANGUAGE,
            batch_size=FASTER_WHISPER_BATCH_SIZE,
            vad_filter=FASTER_WHISPER_VAD_FILTER,
        )
    else:
        segments = transcribe_segments(
            model,
            AUDIO_FILE,
            language=LANGUAGE,
            vad_filter=FASTER_WHISPER_VAD_FILTER,
        )
    elapsed = time.perf_counter() - start
    transcript = segments_text(segments)

    output_file = OUTPUT_DIR / (
        f"{AUDIO_FILE.stem}__{FASTER_WHISPER_MODEL.replace('/', '-')}_{FASTER_WHISPER_COMPUTE_TYPE}_faster_whisper.txt"
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(segments_lines(segments) + "\n", encoding="utf-8")

    return BenchmarkResult(
        backend="faster-whisper",
        model=FASTER_WHISPER_MODEL,
        elapsed_seconds=elapsed,
        audio_seconds=audio_seconds,
        approx_tokens=approx_token_count(transcript),
        transcript=transcript,
        output_file=output_file,
        wer_percent=compute_wer(reference_text, transcript),
    )


def print_result(result: BenchmarkResult) -> None:
    wer_text = "n/a" if result.wer_percent is None else f"{result.wer_percent:.2f}%"
    print(
        f"{result.backend:15} {result.model:18} "
        f"elapsed={result.elapsed_seconds:7.2f}s "
        f"rtf={result.realtime_factor:6.2f}x "
        f"approx_tok_s={result.approx_tokens_per_second:7.2f} "
        f"wer={wer_text:>8} "
        f"out={result.output_file}"
    )


def main() -> int:
    if not AUDIO_FILE.exists():
        print(f"Audio file not found: {AUDIO_FILE}", file=sys.stderr)
        return 1

    audio_seconds = wav_duration_seconds(AUDIO_FILE)
    reference_text = REFERENCE_FILE.read_text(encoding="utf-8") if REFERENCE_FILE.exists() else None

    print(f"Audio: {AUDIO_FILE} ({audio_seconds:.2f}s)")
    if reference_text:
        print(f"Reference: {REFERENCE_FILE}")
    print()

    results = [
        run_pywhispercpp(audio_seconds, reference_text),
        run_faster_whisper(audio_seconds, reference_text),
    ]

    print("\nComparison")
    for result in results:
        print_result(result)

    if len(results) == 2:
        base, candidate = results
        if candidate.elapsed_seconds > 0:
            speedup = base.elapsed_seconds / candidate.elapsed_seconds
            print(f"\nFaster-Whisper speed vs pywhispercpp: {speedup:.2f}x")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
