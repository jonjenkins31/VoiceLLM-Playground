#!/usr/bin/env python3
"""Cache labeled Hugging Face audio for the direct Gemma adapter.

This downloader is intentionally dataset-generic and append-safe. Every cache
row records its dataset, configuration, native split, source label, and license.
It does not create transcripts: it accepts only an existing labeled text field.

Examples:

  # Deterministic 90/10 split for a dataset that only publishes `train`.
  python precompute_external_audio.py --dataset PolyAI/minds14 \
      --config en-US --source minds14:en-US --license CC-BY-4.0 \
      --text-column transcription --partition train \
      --output-split train_minds14

  python precompute_external_audio.py --dataset PolyAI/minds14 \
      --config en-US --source minds14:en-US --license CC-BY-4.0 \
      --text-column transcription --partition validation \
      --output-split validation_minds14

JFK and other benchmark recordings must never be passed to this tool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import train_audio_adapter as core


def _held_out(item_id: str, percent: int) -> bool:
    bucket = int(hashlib.sha1(item_id.encode()).hexdigest()[:8], 16) % 100
    return bucket < percent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--output-split", required=True)
    parser.add_argument("--cache-dir", type=Path, default=core.WORK / "cache")
    parser.add_argument("--audio-column", default="audio")
    parser.add_argument("--text-column", required=True)
    parser.add_argument("--id-column", default="path")
    parser.add_argument("--source", required=True)
    parser.add_argument("--license", required=True)
    parser.add_argument(
        "--partition", choices=("all", "train", "validation"), default="all"
    )
    parser.add_argument("--validation-percent", type=int, default=10)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--min-seconds", type=float, default=0.3)
    parser.add_argument("--max-seconds", type=float, default=29.0)
    parser.add_argument("--shuffle-buffer", type=int, default=0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()
    if not 1 <= args.validation_percent <= 50:
        parser.error("--validation-percent must be in 1..50")

    from datasets import Audio, load_dataset

    output = args.cache_dir / args.output_split.replace(".", "_")
    features_dir = output / "features"
    manifest = output / "manifest.jsonl"
    features_dir.mkdir(parents=True, exist_ok=True)
    completed = set()
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            if line.strip():
                completed.add(json.loads(line)["id"])

    print(
        f"streaming {args.dataset}/{args.config or '-'}:{args.dataset_split}",
        flush=True,
    )
    dataset = load_dataset(
        args.dataset,
        args.config,
        split=args.dataset_split,
        streaming=True,
    ).cast_column(args.audio_column, Audio(decode=False))
    if args.shuffle_buffer:
        dataset = dataset.shuffle(
            seed=args.seed, buffer_size=args.shuffle_buffer
        )

    device = args.device
    if device == "auto":
        import torch

        device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"loading frozen MiniCPM audio front end on {device}", flush=True)
    front_end = core.AudioFrontEnd(device)

    written = 0
    seen = 0
    skipped_partition = 0
    skipped_duration = 0
    started = time.time()
    with manifest.open("a", buffering=1) as out:
        for row in dataset:
            seen += 1
            raw_id = str(row.get(args.id_column) or seen)
            item_id = f"{args.source}:{raw_id}"
            held_out = _held_out(item_id, args.validation_percent)
            if (
                (args.partition == "train" and held_out)
                or (args.partition == "validation" and not held_out)
            ):
                skipped_partition += 1
                continue
            if item_id in completed:
                continue
            text = str(row.get(args.text_column) or "").strip()
            if not text:
                continue
            waveform, rate = core._read_audio(row[args.audio_column])
            seconds = len(waveform) / rate
            if seconds < args.min_seconds or seconds > args.max_seconds:
                skipped_duration += 1
                continue
            features = front_end(waveform)
            feature_path = features_dir / (core._safe_id(item_id) + ".npy")
            np.save(feature_path, features.astype(np.float16))
            record = {
                "id": item_id,
                "text": text,
                "seconds": seconds,
                "frames": int(features.shape[0]),
                "feature": str(feature_path.relative_to(output)),
                "split": args.output_split,
                "source": args.source,
                "dataset": args.dataset,
                "dataset_config": args.config,
                "dataset_split": args.dataset_split,
                "license": args.license,
                "partition": args.partition,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            if written == 1 or written % args.log_every == 0:
                print(
                    f"cached {written} / {seen} seen: {raw_id}, "
                    f"{seconds:.2f}s -> {features.shape}",
                    flush=True,
                )
            if args.max_examples and written >= args.max_examples:
                break
    summary = {
        "dataset": args.dataset,
        "config": args.config,
        "source": args.source,
        "license": args.license,
        "partition": args.partition,
        "written": written,
        "seen": seen,
        "skipped_partition": skipped_partition,
        "skipped_duration": skipped_duration,
        "elapsed_s": time.time() - started,
        "manifest": str(manifest),
    }
    print("RESULT " + json.dumps(summary, sort_keys=True), flush=True)
    # Avoid a known macOS/PyTorch Metal teardown wait after all files close.
    if device == "mps":
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
