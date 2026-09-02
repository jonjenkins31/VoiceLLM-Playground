#!/usr/bin/env python3
"""Benchmark a local voice pipeline: Faster-Whisper STT -> llama.cpp LLM.

Purpose:
    Use the sample audio files in this repo, transcribe each one with
    Faster-Whisper, then send the transcript to a local GGUF model through
    llama-cpp-python. Reports STT latency separately from LLM TTFT/decode.

How to use:
    Press the IDE play button, or run:
    ./.venv/bin/python FasterWhisper/faster_whisper_examples/benchmarks/bench_faster_whisper_llamacpp_pipeline.py
"""

from __future__ import annotations

import argparse
import gc
import re
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from faster_whisper_examples.common import build_model, segments_text, transcribe_segments


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LLAMACPP_MODEL = Path(
    "/Users/jonathanjenkins/.lmstudio/models/lmstudio-community/"
    "gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-Q4_K_M.gguf"
)
DEFAULT_AUDIO_FILES = [
    PROJECT_ROOT / "PywisperCpp/samples/jfk_moon.wav",
    PROJECT_ROOT / "PywisperCpp/samples/JFKwechoosemoonspeech.wav",
    PROJECT_ROOT / "PywisperCpp/samples/jfk_moon_full.wav",
]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "FasterWhisper/outputs/pipeline_benchmarks"


@dataclass
class AudioRun:
    audio_file: Path
    audio_seconds: float
    transcript_words: int
    stt_seconds: float
    llm_ttft_seconds: float
    llm_decode_seconds: float
    llm_tokens: int
    transcript_file: Path
    reply_file: Path

    @property
    def stt_realtime_factor(self) -> float:
        return self.audio_seconds / self.stt_seconds if self.stt_seconds > 0 else 0.0

    @property
    def llm_decode_tps(self) -> float:
        if self.llm_decode_seconds <= 0 or self.llm_tokens <= 1:
            return 0.0
        return (self.llm_tokens - 1) / self.llm_decode_seconds

    @property
    def total_seconds(self) -> float:
        return self.stt_seconds + self.llm_ttft_seconds + self.llm_decode_seconds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark Faster-Whisper -> llama.cpp on sample audio.")
    parser.add_argument("--audio", nargs="*", type=Path, default=DEFAULT_AUDIO_FILES)
    parser.add_argument("--stt-model", default="distil-large-v3")
    parser.add_argument("--stt-device", default="auto")
    parser.add_argument("--stt-compute-type", default="int8_float16")
    parser.add_argument("--language", default="en")
    parser.add_argument("--llm-model", type=Path, default=DEFAULT_LLAMACPP_MODEL)
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--gpu-layers", type=int, default=-1)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def audio_duration_seconds(path: Path) -> float:
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as wav:
            return wav.getnframes() / float(wav.getframerate())
    return 0.0


def count_words(text: str) -> int:
    return len(re.findall(r"\b[\w']+\b", text))


def load_llamacpp(args: argparse.Namespace):
    from llama_cpp import Llama

    model_path = args.llm_model.expanduser()
    if not model_path.exists():
        raise SystemExit(f"llama.cpp model file not found: {model_path}")

    kwargs = {
        "model_path": str(model_path),
        "n_ctx": args.ctx,
        "n_gpu_layers": args.gpu_layers,
        "verbose": False,
    }
    if args.threads is not None:
        kwargs["n_threads"] = args.threads

    print(f"[llama.cpp] loading {model_path.name}...", flush=True)
    start = time.perf_counter()
    llm = Llama(**kwargs)
    load_seconds = time.perf_counter() - start

    start = time.perf_counter()
    llm.create_chat_completion(messages=[{"role": "user", "content": "hi"}], max_tokens=1, temperature=0.0)
    warm_seconds = time.perf_counter() - start
    print(f"[llama.cpp] load={load_seconds:.2f}s warm={warm_seconds:.2f}s")
    return llm, load_seconds, warm_seconds


def ask_llm(llm, transcript: str, args: argparse.Namespace) -> tuple[str, float, float, int]:
    prompt = (
        "You are benchmarking a local voice assistant. The user just said this transcript:\n\n"
        f"{transcript}\n\n"
        "Reply in one concise sentence with what you understood."
    )
    first_token_at: float | None = None
    parts: list[str] = []
    start = time.perf_counter()

    for chunk in llm.create_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        stream=True,
    ):
        delta = chunk["choices"][0].get("delta", {}).get("content", "")
        if not delta:
            continue
        if first_token_at is None:
            first_token_at = time.perf_counter()
        parts.append(delta)

    end = time.perf_counter()
    reply = "".join(parts).strip()
    ttft = (first_token_at - start) if first_token_at else 0.0
    decode = (end - first_token_at) if first_token_at else (end - start)
    tokens = len(llm.tokenize(reply.encode("utf-8"), add_bos=False)) if reply else 0
    return reply, ttft, decode, tokens


def run_audio_file(audio_file: Path, stt_model, llm, args: argparse.Namespace) -> AudioRun:
    audio_file = audio_file.expanduser()
    if not audio_file.exists():
        raise FileNotFoundError(audio_file)

    print(f"\n[audio] {audio_file}")
    audio_seconds = audio_duration_seconds(audio_file)

    start = time.perf_counter()
    segments = transcribe_segments(
        stt_model,
        audio_file,
        language=args.language,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    stt_seconds = time.perf_counter() - start
    transcript = segments_text(segments)
    print(f"[stt] {stt_seconds:.2f}s rtf={audio_seconds / stt_seconds if stt_seconds else 0.0:.2f}x")

    reply, ttft, decode, tokens = ask_llm(llm, transcript, args)
    print(f"[llm] ttft={ttft * 1000:.0f}ms decode={decode:.2f}s tps={(tokens - 1) / decode if decode > 0 and tokens > 1 else 0.0:.1f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = audio_file.stem
    transcript_file = args.output_dir / f"{stem}__faster_whisper_transcript.txt"
    reply_file = args.output_dir / f"{stem}__llamacpp_reply.txt"
    transcript_file.write_text(transcript + "\n", encoding="utf-8")
    reply_file.write_text(reply + "\n", encoding="utf-8")

    return AudioRun(
        audio_file=audio_file,
        audio_seconds=audio_seconds,
        transcript_words=count_words(transcript),
        stt_seconds=stt_seconds,
        llm_ttft_seconds=ttft,
        llm_decode_seconds=decode,
        llm_tokens=tokens,
        transcript_file=transcript_file,
        reply_file=reply_file,
    )


def print_summary(runs: list[AudioRun], llm_load_seconds: float, llm_warm_seconds: float) -> None:
    print("\nSUMMARY")
    print(f"llm_load={llm_load_seconds:.2f}s llm_warm={llm_warm_seconds:.2f}s")
    print(
        f"{'audio':<32}{'audio_s':>9}{'stt_s':>9}{'stt_rtf':>9}"
        f"{'words':>8}{'ttft':>9}{'llm_tps':>10}{'total_s':>10}"
    )
    print("-" * 104)
    for run in runs:
        print(
            f"{run.audio_file.name:<32}"
            f"{run.audio_seconds:>9.2f}"
            f"{run.stt_seconds:>9.2f}"
            f"{run.stt_realtime_factor:>9.2f}"
            f"{run.transcript_words:>8}"
            f"{run.llm_ttft_seconds * 1000:>8.0f}ms"
            f"{run.llm_decode_tps:>9.1f}"
            f"{run.total_seconds:>10.2f}"
        )

    print("\nOutputs")
    for run in runs:
        print(f"- {run.transcript_file}")
        print(f"- {run.reply_file}")


def main() -> int:
    args = build_parser().parse_args()

    audio_files = [path for path in args.audio if path.exists()]
    missing = [path for path in args.audio if not path.exists()]
    for path in missing:
        print(f"[skip] missing audio file: {path}", file=sys.stderr)
    if not audio_files:
        raise SystemExit("No audio files found.")

    print(f"[stt] loading {args.stt_model} ({args.stt_compute_type})...")
    stt_model = build_model(
        args.stt_model,
        device=args.stt_device,
        compute_type=args.stt_compute_type,
    )
    llm, llm_load_seconds, llm_warm_seconds = load_llamacpp(args)

    runs = [run_audio_file(path, stt_model, llm, args) for path in audio_files]
    print_summary(runs, llm_load_seconds, llm_warm_seconds)

    del stt_model, llm
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
