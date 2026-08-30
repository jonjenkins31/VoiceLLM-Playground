#!/usr/bin/env python3
"""Replay held-out LibriSpeech through the production live transcript path.

This is a model-bearing regression, not part of the fast unit-test suite.  It
feeds 100 ms frames, runs the same IncrementalTranscriber and
TranscriptCommitLedger used by voice_concurrent_fullduplex.py, and scores the
exact committed text that the terminal would print.

The first run downloads selected CC BY 4.0 LibriSpeech clips and preserves them
with a manifest in the result directory.  Pass that manifest to --manifest to
replay precisely the same audio without dataset/network access.

Examples:
  python librispeech_realtime_benchmark.py --speakers 4 --per-speaker 3
  python librispeech_realtime_benchmark.py --manifest results/.../source_manifest.jsonl
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import shutil
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf


HERE = Path(__file__).resolve().parent
PRODUCTION = HERE.parent
sys.path.insert(0, str(PRODUCTION))

from voice_concurrent_fullduplex import (  # noqa: E402
    IncrementalTranscriber,
    TranscriptCommitLedger,
)


SAMPLE_RATE = 16_000
BLOCK_S = 0.1
BLOCK_SAMPLES = int(SAMPLE_RATE * BLOCK_S)
NON_SPEECH = {"applause", "laughter", "music", "cheering"}
NUMBERS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    "10": "ten", "11": "eleven", "12": "twelve", "13": "thirteen",
    "14": "fourteen", "15": "fifteen", "16": "sixteen",
    "17": "seventeen", "18": "eighteen", "19": "nineteen",
    "20": "twenty", "30": "thirty", "40": "forty", "50": "fifty",
    "60": "sixty", "70": "seventy", "80": "eighty", "90": "ninety",
    "100": "hundred", "1000": "thousand",
}


@dataclass
class SampleResult:
    id: str
    speaker_id: str
    chapter_id: str
    seconds: float
    reference: str
    committed: str
    substitutions: int
    deletions: int
    insertions: int
    reference_words: int
    wer: float
    speed_x: float
    compute_seconds: float
    finalize_ms: float
    first_preview_audio_s: float | None
    live_updates: int
    commits: int
    longest_excess_repeat_words: int
    longest_excess_repeat: str


def normalized_words(text: str) -> list[str]:
    return [
        NUMBERS.get(word, word)
        for word in re.findall(r"[a-z0-9']+", text.lower())
        if word not in NON_SPEECH
    ]


def word_errors(reference: str, candidate: str) -> tuple[int, int, int, int]:
    """Return substitutions, deletions, insertions and reference word count."""
    ref = normalized_words(reference)
    hyp = normalized_words(candidate)
    # Each cell is (total edits, substitutions, deletions, insertions).  The
    # explicit counts make the report useful without adding a jiwer dependency.
    previous = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i, ref_word in enumerate(ref, start=1):
        current = [(i, 0, i, 0)]
        for j, hyp_word in enumerate(hyp, start=1):
            if ref_word == hyp_word:
                current.append(previous[j - 1])
                continue
            sub = previous[j - 1]
            delete = previous[j]
            insert = current[j - 1]
            choices = [
                (sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                (delete[0] + 1, delete[1], delete[2] + 1, delete[3]),
                (insert[0] + 1, insert[1], insert[2], insert[3] + 1),
            ]
            current.append(min(choices, key=lambda item: item[0]))
        previous = current
    _, substitutions, deletions, insertions = previous[-1]
    return substitutions, deletions, insertions, len(ref)


def longest_excess_repeat(reference: str, candidate: str,
                          minimum_words: int = 4) -> tuple[int, str]:
    """Find a repeated candidate phrase that was not repeated in the truth."""
    ref = normalized_words(reference)
    hyp = normalized_words(candidate)
    upper = min(30, len(hyp) // 2)
    for size in range(upper, minimum_words - 1, -1):
        ref_counts = Counter(tuple(ref[i:i + size])
                             for i in range(len(ref) - size + 1))
        hyp_counts = Counter(tuple(hyp[i:i + size])
                             for i in range(len(hyp) - size + 1))
        excess = [phrase for phrase, count in hyp_counts.items()
                  if count > 1 and count > ref_counts[phrase]]
        if excess:
            phrase = sorted(excess)[0]
            return size, " ".join(phrase)
    return 0, ""


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1)]


def read_audio(source: bytes | Path) -> np.ndarray:
    handle = io.BytesIO(source) if isinstance(source, bytes) else source
    waveform, rate = sf.read(handle, dtype="float32", always_2d=False)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly

        divisor = math.gcd(rate, SAMPLE_RATE)
        waveform = resample_poly(
            waveform, SAMPLE_RATE // divisor, rate // divisor
        ).astype(np.float32)
    return np.asarray(waveform, dtype=np.float32).reshape(-1)


def acquire_samples(args, output: Path) -> list[dict]:
    """Download a speaker-balanced subset and preserve its original FLACs."""
    from datasets import Audio, load_dataset

    dataset = load_dataset(
        "openslr/librispeech_asr", "clean", split=args.split, streaming=True
    )
    dataset = dataset.cast_column("audio", Audio(decode=False))
    if args.shuffle_buffer:
        dataset = dataset.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)

    audio_dir = output / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    speakers: list[str] = []
    counts: Counter[str] = Counter()
    selected: list[dict] = []
    target = args.speakers * args.per_speaker

    for row in dataset:
        speaker = str(row["speaker_id"])
        if speaker not in speakers:
            if len(speakers) >= args.speakers:
                continue
            speakers.append(speaker)
        if counts[speaker] >= args.per_speaker:
            continue
        raw = row["audio"].get("bytes")
        if not raw:
            source = row["audio"].get("path")
            if not source:
                continue
            raw = Path(source).read_bytes()
        waveform = read_audio(raw)
        seconds = waveform.size / SAMPLE_RATE
        if seconds < args.min_seconds or seconds > args.max_seconds:
            continue
        clip_path = audio_dir / f"{row['id']}.flac"
        clip_path.write_bytes(raw)
        selected.append({
            "id": str(row["id"]),
            "speaker_id": speaker,
            "chapter_id": str(row["chapter_id"]),
            "seconds": seconds,
            "text": str(row["text"]).strip(),
            "audio": str(clip_path.relative_to(output)),
            "source": f"openslr/librispeech_asr clean/{args.split}",
        })
        counts[speaker] += 1
        print(f"selected {row['id']} ({seconds:.2f}s, speaker {speaker})", flush=True)
        if len(selected) >= target and all(
                counts[speaker_id] >= args.per_speaker for speaker_id in speakers):
            break

    if len(selected) < target:
        raise RuntimeError(
            f"only found {len(selected)}/{target} eligible samples across "
            f"{len(speakers)}/{args.speakers} speakers"
        )
    manifest = output / "source_manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in selected))
    return selected


def samples_from_manifest(manifest: Path, output: Path) -> list[dict]:
    source_root = manifest.resolve().parent
    rows = [json.loads(line) for line in manifest.read_text().splitlines()
            if line.strip()]
    audio_dir = output / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    copied: list[dict] = []
    for row in rows:
        source = (source_root / row["audio"]).resolve()
        target = audio_dir / source.name
        if source != target.resolve():
            shutil.copy2(source, target)
        item = dict(row)
        item["audio"] = str(target.relative_to(output))
        copied.append(item)
    (output / "source_manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in copied)
    )
    return copied


def replay_sample(row: dict, output: Path, model,
                  decode_every_s: float) -> SampleResult:
    waveform = read_audio(output / row["audio"])
    engine = IncrementalTranscriber(model, language="en", stable_passes=2)
    ledger = TranscriptCommitLedger()
    printed: list[str] = []
    next_decode = decode_every_s
    first_preview_audio_s = None
    live_updates = 0
    compute_s = 0.0

    for start in range(0, waveform.size, BLOCK_SAMPLES):
        engine.feed(waveform[start:start + BLOCK_SAMPLES])
        heard_s = min(waveform.size, start + BLOCK_SAMPLES) / SAMPLE_RATE
        if heard_s + 1e-9 < next_decode:
            continue
        decode_start = time.perf_counter()
        newly = engine.decode_pass()
        compute_s += time.perf_counter() - decode_start
        first_index = len(engine.all_committed) - len(newly)
        for index, sentence in enumerate(newly, start=first_index):
            printed.extend(text for _, text in ledger.accept(index, sentence))
        if engine.display_text():
            live_updates += 1
            if first_preview_audio_s is None:
                first_preview_audio_s = heard_s
        next_decode += decode_every_s

    finalize_start = time.perf_counter()
    engine.flush()
    finalize_ms = (time.perf_counter() - finalize_start) * 1000
    compute_s += finalize_ms / 1000
    printed.extend(text for _, text in ledger.finish(list(engine.all_committed)))
    committed = " ".join(printed).strip()
    substitutions, deletions, insertions, reference_words = word_errors(
        row["text"], committed
    )
    repeat_words, repeat_text = longest_excess_repeat(row["text"], committed)
    edits = substitutions + deletions + insertions
    seconds = waveform.size / SAMPLE_RATE
    return SampleResult(
        id=row["id"],
        speaker_id=str(row["speaker_id"]),
        chapter_id=str(row["chapter_id"]),
        seconds=seconds,
        reference=row["text"],
        committed=committed,
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
        reference_words=reference_words,
        wer=edits / reference_words if reference_words else 0.0,
        speed_x=seconds / compute_s if compute_s else float("inf"),
        compute_seconds=compute_s,
        finalize_ms=finalize_ms,
        first_preview_audio_s=first_preview_audio_s,
        live_updates=live_updates,
        commits=len(printed),
        longest_excess_repeat_words=repeat_words,
        longest_excess_repeat=repeat_text,
    )


def write_report(args, output: Path, results: list[SampleResult],
                 load_seconds: float) -> bool:
    reference_words = sum(item.reference_words for item in results)
    substitutions = sum(item.substitutions for item in results)
    deletions = sum(item.deletions for item in results)
    insertions = sum(item.insertions for item in results)
    edits = substitutions + deletions + insertions
    audio_seconds = sum(item.seconds for item in results)
    compute_seconds = sum(item.compute_seconds for item in results)
    repeated = [item for item in results if item.longest_excess_repeat_words]
    previews = [item.first_preview_audio_s for item in results
                if item.first_preview_audio_s is not None]
    aggregate = {
        "samples": len(results),
        "speakers": len({item.speaker_id for item in results}),
        "audio_seconds": audio_seconds,
        "reference_words": reference_words,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "wer": edits / reference_words if reference_words else 0.0,
        "speed_x": audio_seconds / compute_seconds if compute_seconds else None,
        "compute_seconds": compute_seconds,
        "model_load_seconds": load_seconds,
        "median_finalize_ms": statistics.median(item.finalize_ms for item in results),
        "p90_finalize_ms": percentile([item.finalize_ms for item in results], 0.9),
        "median_first_preview_audio_s": statistics.median(previews) if previews else None,
        "clips_with_excess_repeat": len(repeated),
        "max_excess_repeat_words": max(
            (item.longest_excess_repeat_words for item in results), default=0
        ),
    }
    passed = (
        aggregate["wer"] <= args.max_wer
        and aggregate["speed_x"] >= args.min_speed_x
        and not repeated
    )
    aggregate["passed"] = passed
    aggregate["thresholds"] = {
        "max_wer": args.max_wer,
        "min_speed_x": args.min_speed_x,
        "clips_with_excess_repeat": 0,
    }
    (output / "results.json").write_text(json.dumps({
        "configuration": {
            "model": args.model,
            "split": args.split,
            "decode_every_s": args.decode_every,
            "source_manifest": str(args.manifest) if args.manifest else None,
        },
        "aggregate": aggregate,
        "samples": [asdict(item) for item in results],
    }, indent=2, ensure_ascii=False) + "\n")
    (output / "terminal_transcript.txt").write_text("\n".join(
        f"[COMMITTED user/{item.id}] {item.committed}" for item in results
    ) + "\n")

    lines = [
        "# LibriSpeech simulated-live production STT benchmark",
        "",
        f"- Model: `{args.model}`",
        f"- Samples: {len(results)} clips / {aggregate['speakers']} speakers / "
        f"{audio_seconds:.1f} seconds",
        f"- Word error rate: **{aggregate['wer'] * 100:.2f}%** "
        f"(S={substitutions}, D={deletions}, I={insertions}, N={reference_words})",
        f"- Inference throughput: **{aggregate['speed_x']:.2f}x realtime** "
        f"(model load excluded)",
        f"- Final tail decode: {aggregate['median_finalize_ms']:.0f} ms median / "
        f"{aggregate['p90_finalize_ms']:.0f} ms p90",
        f"- First terminal LIVE preview: "
        f"{aggregate['median_first_preview_audio_s']:.1f} seconds of received audio "
        f"(median)" if previews else "- First terminal LIVE preview: none",
        f"- Excess repeated phrases (4+ words): **{len(repeated)} clips**",
        f"- Verdict: **{'PASS' if passed else 'FAIL'}**",
        "",
        "The scored candidate is the indexed COMMITTED transcript—the same text",
        "delivered to the production terminal/session log. Provisional LIVE text",
        "may change and is deliberately excluded from the LLM context and WER.",
        "",
        "Source: OpenSLR SLR12 / `openslr/librispeech_asr`, clean development",
        "split. LibriSpeech is CC BY 4.0. Audio IDs and original FLAC clips are",
        "preserved beside this report for exact offline replay.",
        "",
        "## Per clip",
        "",
        "| ID | Speaker | Seconds | WER | Speed | Finalize | Repeat |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in results:
        repeat = (f"{item.longest_excess_repeat_words} words"
                  if item.longest_excess_repeat_words else "none")
        lines.append(
            f"| {item.id} | {item.speaker_id} | {item.seconds:.2f} | "
            f"{item.wer * 100:.1f}% | {item.speed_x:.2f}x | "
            f"{item.finalize_ms:.0f} ms | {repeat} |"
        )
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n")
    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="large-v3-turbo")
    parser.add_argument("--split", default="validation",
                        choices=["validation", "test", "train.100"])
    parser.add_argument("--speakers", type=int, default=4)
    parser.add_argument("--per-speaker", type=int, default=3)
    parser.add_argument("--min-seconds", type=float, default=1.0)
    parser.add_argument("--max-seconds", type=float, default=10.0)
    parser.add_argument("--shuffle-buffer", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260820)
    parser.add_argument("--decode-every", type=float, default=2.0)
    parser.add_argument("--manifest", type=Path,
                        help="replay a source_manifest.jsonl instead of downloading")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-wer", type=float, default=0.10)
    parser.add_argument("--min-speed-x", type=float, default=1.2)
    args = parser.parse_args()
    if args.speakers < 1 or args.per_speaker < 1 or args.decode_every <= 0:
        parser.error("speakers, per-speaker and decode-every must be positive")

    output = args.output or (
        PRODUCTION / "tests" / "results" /
        f"librispeech_{datetime.now().strftime('%Y-%m-%d_%H%M%S')}"
    )
    output.mkdir(parents=True, exist_ok=True)
    if args.manifest:
        samples = samples_from_manifest(args.manifest, output)
    else:
        samples = acquire_samples(args, output)

    from pywhispercpp.model import Model

    print(f"loading production STT model {args.model}", flush=True)
    started = time.perf_counter()
    model = Model(args.model, print_realtime=False, print_progress=False,
                  language="en")
    load_seconds = time.perf_counter() - started
    print(f"model ready in {load_seconds:.1f}s", flush=True)

    results: list[SampleResult] = []
    for number, row in enumerate(samples, start=1):
        result = replay_sample(row, output, model, args.decode_every)
        results.append(result)
        repeat = (f" REPEAT={result.longest_excess_repeat_words}w"
                  if result.longest_excess_repeat_words else "")
        print(f"\n[COMMITTED user/{result.id}] {result.committed}", flush=True)
        print(f"[{number:02d}/{len(samples):02d}] WER={result.wer * 100:.1f}% "
              f"speed={result.speed_x:.2f}x finalize={result.finalize_ms:.0f}ms"
              f"{repeat}", flush=True)

    passed = write_report(args, output, results, load_seconds)
    print(f"\n{'PASS' if passed else 'FAIL'} — results: {output}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        exit_code = main()
    except Exception:
        import traceback

        traceback.print_exc()
        exit_code = 2
    # datasets streaming can leave a downloader thread alive on macOS. All
    # manifests/results are fsynced by close before this process-owned exit.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
