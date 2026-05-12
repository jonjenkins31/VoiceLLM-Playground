#!/usr/bin/env python3
"""Realtime-ish chunk benchmark: pywhispercpp vs Faster-Whisper.

Purpose:
    Split sample WAV files into short phrase-sized chunks and transcribe the
    same chunks with both backends. This is a better proxy for live assistant
    latency than a single long-file benchmark.
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from jiwer import wer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "PywisperCpp"))

from faster_whisper_examples.common import build_model as build_faster_model
from faster_whisper_examples.common import transcribe_text as faster_transcribe_text
from pywhispercpp_examples.common import build_model as build_py_model
from pywhispercpp_examples.common import segments_text as py_segments_text


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_AUDIO = PROJECT_ROOT / "PywisperCpp/samples/jfk_moon.wav"
DEFAULT_REFERENCE = PROJECT_ROOT / "PywisperCpp/samples/jfk_moon_full.txt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "FasterWhisper/outputs/realtime_chunk_benchmarks"


@dataclass
class BackendStats:
    backend: str
    model: str
    load_seconds: float
    chunk_seconds: list[float]
    transcript: str
    wer_percent: float | None

    @property
    def total_seconds(self) -> float:
        return sum(self.chunk_seconds)

    @property
    def mean_seconds(self) -> float:
        return statistics.mean(self.chunk_seconds) if self.chunk_seconds else 0.0

    @property
    def median_seconds(self) -> float:
        return statistics.median(self.chunk_seconds) if self.chunk_seconds else 0.0

    @property
    def p95_seconds(self) -> float:
        if not self.chunk_seconds:
            return 0.0
        if len(self.chunk_seconds) == 1:
            return self.chunk_seconds[0]
        return statistics.quantiles(self.chunk_seconds, n=20)[18]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare pywhispercpp and Faster-Whisper on short audio chunks.")
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--chunk-seconds", type=float, default=5.0)
    parser.add_argument("--max-chunks", type=int, default=0, help="0 means all chunks.")
    parser.add_argument("--min-rms", type=float, default=0.002, help="Skip chunks quieter than this RMS.")
    parser.add_argument("--language", default="en")
    parser.add_argument("--py-model", default="medium.en")
    parser.add_argument("--py-threads", type=int, default=None)
    parser.add_argument("--fw-model", default="distil-large-v3")
    parser.add_argument("--fw-device", default="auto")
    parser.add_argument("--fw-compute-type", default="int8_float16")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def clean_transcript(text: str) -> str:
    text = re.sub(r"\[.*?\]|\(.*?\)", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text.lower()).strip()


def load_wav_float32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav:
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        frames = wav.readframes(wav.getnframes())

    if width != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sample width {width}: {path}")

    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if sample_rate != 16000:
        raise ValueError(f"Expected 16 kHz WAV for this benchmark, got {sample_rate}: {path}")
    return audio, sample_rate


def chunk_audio(audio: np.ndarray, sample_rate: int, chunk_seconds: float, min_rms: float, max_chunks: int) -> list[np.ndarray]:
    chunk_samples = int(sample_rate * chunk_seconds)
    chunks: list[np.ndarray] = []
    for start in range(0, len(audio), chunk_samples):
        chunk = audio[start:start + chunk_samples]
        if len(chunk) < sample_rate * 0.5:
            continue
        rms = float(np.sqrt(np.mean(np.square(chunk))))
        if rms < min_rms:
            continue
        chunks.append(chunk.astype(np.float32, copy=False))
        if max_chunks and len(chunks) >= max_chunks:
            break
    return chunks


def compute_wer(reference: Path, transcript: str) -> float | None:
    if not reference.exists():
        return None
    reference_text = reference.read_text(encoding="utf-8")
    return wer(clean_transcript(reference_text), clean_transcript(transcript)) * 100


def run_pywhispercpp(chunks: list[np.ndarray], args: argparse.Namespace) -> BackendStats:
    print(f"\n[pywhispercpp] loading {args.py_model}...")
    start = time.perf_counter()
    model = build_py_model(
        args.py_model,
        language=args.language,
        n_threads=args.py_threads,
        single_segment=True,
        no_context=True,
    )
    load_seconds = time.perf_counter() - start

    times: list[float] = []
    texts: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        start = time.perf_counter()
        segments = model.transcribe(chunk, language=args.language)
        elapsed = time.perf_counter() - start
        text = py_segments_text(segments)
        times.append(elapsed)
        texts.append(text)
        print(f"  chunk {index:02d}: {elapsed:.2f}s {text[:80]!r}")

    transcript = " ".join(text for text in texts if text).strip()
    return BackendStats(
        backend="pywhispercpp",
        model=args.py_model,
        load_seconds=load_seconds,
        chunk_seconds=times,
        transcript=transcript,
        wer_percent=compute_wer(args.reference, transcript),
    )


def run_faster_whisper(chunks: list[np.ndarray], args: argparse.Namespace) -> BackendStats:
    print(f"\n[faster-whisper] loading {args.fw_model} ({args.fw_compute_type})...")
    start = time.perf_counter()
    model = build_faster_model(
        args.fw_model,
        device=args.fw_device,
        compute_type=args.fw_compute_type,
    )
    load_seconds = time.perf_counter() - start

    times: list[float] = []
    texts: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        start = time.perf_counter()
        text = faster_transcribe_text(
            model,
            chunk,
            language=args.language,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        texts.append(text)
        print(f"  chunk {index:02d}: {elapsed:.2f}s {text[:80]!r}")

    transcript = " ".join(text for text in texts if text).strip()
    return BackendStats(
        backend="faster-whisper",
        model=args.fw_model,
        load_seconds=load_seconds,
        chunk_seconds=times,
        transcript=transcript,
        wer_percent=compute_wer(args.reference, transcript),
    )


def write_outputs(results: list[BackendStats], args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audio_stem = args.audio.stem
    for result in results:
        path = args.output_dir / f"{audio_stem}__{result.backend}_{result.model.replace('/', '-')}.txt"
        path.write_text(result.transcript + "\n", encoding="utf-8")
        print(f"[wrote] {path}")


def print_summary(results: list[BackendStats], audio_seconds: float, chunk_count: int) -> None:
    print("\nSUMMARY")
    print(f"audio_seconds={audio_seconds:.2f} chunks={chunk_count}")
    print(f"{'backend':<16}{'model':<18}{'load':>8}{'total':>9}{'rtf':>8}{'mean':>8}{'median':>9}{'p95':>8}{'wer':>9}")
    print("-" * 96)
    for result in results:
        rtf = audio_seconds / result.total_seconds if result.total_seconds > 0 else 0.0
        wer_text = "n/a" if result.wer_percent is None else f"{result.wer_percent:.2f}%"
        print(
            f"{result.backend:<16}"
            f"{result.model:<18}"
            f"{result.load_seconds:>7.2f}s"
            f"{result.total_seconds:>8.2f}s"
            f"{rtf:>8.2f}"
            f"{result.mean_seconds:>7.2f}s"
            f"{result.median_seconds:>8.2f}s"
            f"{result.p95_seconds:>7.2f}s"
            f"{wer_text:>9}"
        )

    if len(results) == 2 and results[1].total_seconds > 0:
        speedup = results[0].total_seconds / results[1].total_seconds
        print(f"\nFaster-Whisper chunk throughput vs pywhispercpp: {speedup:.2f}x")


def main() -> int:
    args = build_parser().parse_args()
    if not args.audio.exists():
        print(f"Audio file not found: {args.audio}", file=sys.stderr)
        return 1

    audio, sample_rate = load_wav_float32(args.audio)
    chunks = chunk_audio(audio, sample_rate, args.chunk_seconds, args.min_rms, args.max_chunks)
    if not chunks:
        print("No chunks survived filtering.", file=sys.stderr)
        return 1

    chunk_audio_seconds = sum(len(chunk) for chunk in chunks) / sample_rate
    print(f"Audio: {args.audio}")
    print(f"Chunking: {len(chunks)} chunks, {args.chunk_seconds:.1f}s target, {chunk_audio_seconds:.2f}s kept")

    results = [
        run_pywhispercpp(chunks, args),
        run_faster_whisper(chunks, args),
    ]
    print_summary(results, chunk_audio_seconds, len(chunks))
    write_outputs(results, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
