#!/usr/bin/env python3
"""Cache an unpacked FLEURS locale for direct audio-adapter training.

FLEURS TSV rows contain no header and use this published layout:
id, filename, raw transcription, normalized transcription, characters,
sample count, gender. Native train/dev/test splits should be written to
different cache splits; this tool never manufactures a validation split.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

import train_audio_adapter as core


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsv", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--native-split", required=True)
    parser.add_argument("--output-split", required=True)
    parser.add_argument("--cache-dir", type=Path, default=core.WORK / "cache")
    parser.add_argument("--source", default="fleurs:en_us")
    parser.add_argument("--license", default="CC-BY-4.0")
    parser.add_argument("--min-seconds", type=float, default=0.3)
    parser.add_argument("--max-seconds", type=float, default=29.0)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()

    rows = []
    with args.tsv.open(newline="") as source_file:
        for fields in csv.reader(source_file, delimiter="\t"):
            if len(fields) < 6:
                raise ValueError(f"malformed FLEURS row with {len(fields)} fields")
            # Gender is optional in the published TSV and a missing trailing
            # field is omitted entirely by the CSV parser.
            rows.append((fields + [""])[:7])
    random.Random(args.seed).shuffle(rows)

    output = args.cache_dir / args.output_split.replace(".", "_")
    features_dir = output / "features"
    manifest = output / "manifest.jsonl"
    features_dir.mkdir(parents=True, exist_ok=True)
    completed = set()
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            if line.strip():
                completed.add(json.loads(line)["id"])

    device = args.device
    if device == "auto":
        import torch

        device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(
        f"loading {len(rows)} FLEURS {args.native_split} labels; "
        f"front end={device}",
        flush=True,
    )
    front_end = core.AudioFrontEnd(device)

    written = 0
    skipped_duration = 0
    started = time.time()
    with manifest.open("a", buffering=1) as out:
        for row_id, filename, raw_text, text, characters, samples, gender in rows:
            del characters, samples
            item_id = f"{args.source}:{args.native_split}:{row_id}:{filename}"
            if item_id in completed:
                continue
            audio_path = args.audio_dir / filename
            if not audio_path.exists():
                raise FileNotFoundError(audio_path)
            waveform, rate = core._read_audio(
                {"path": str(audio_path), "bytes": None}
            )
            seconds = len(waveform) / rate
            if seconds < args.min_seconds or seconds > args.max_seconds:
                skipped_duration += 1
                continue
            features = front_end(waveform)
            feature_path = features_dir / (core._safe_id(item_id) + ".npy")
            np.save(feature_path, features.astype(np.float16))
            record = {
                "id": item_id,
                "text": text.strip(),
                "raw_text": raw_text.strip(),
                "seconds": seconds,
                "frames": int(features.shape[0]),
                "feature": str(feature_path.relative_to(output)),
                "split": args.output_split,
                "source": args.source,
                "dataset": "google/fleurs",
                "dataset_config": "en_us",
                "dataset_split": args.native_split,
                "license": args.license,
                "gender": gender,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            if written == 1 or written % args.log_every == 0:
                print(
                    f"cached {written}: {filename}, {seconds:.2f}s "
                    f"-> {features.shape}",
                    flush=True,
                )
            if args.max_examples and written >= args.max_examples:
                break
    summary = {
        "dataset": "google/fleurs",
        "config": "en_us",
        "native_split": args.native_split,
        "source": args.source,
        "license": args.license,
        "labels": len(rows),
        "written": written,
        "skipped_duration": skipped_duration,
        "elapsed_s": time.time() - started,
        "manifest": str(manifest),
    }
    print("RESULT " + json.dumps(summary, sort_keys=True), flush=True)
    if device == "mps":
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
