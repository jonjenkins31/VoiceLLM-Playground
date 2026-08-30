#!/usr/bin/env python3
"""Create leak-free train/validation views of an existing audio cache.

Only manifests are written. Feature paths point back to the source cache, so a
multi-gigabyte frozen-front-end cache is not copied. Partition membership is a
stable SHA-1 hash of ``source:id`` and every output row receives normalized
dataset provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def _is_validation(key: str, percent: int) -> bool:
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % 100 < percent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--input-split", required=True)
    parser.add_argument("--train-output", required=True)
    parser.add_argument("--validation-output", required=True)
    parser.add_argument("--validation-percent", type=int, default=10)
    parser.add_argument("--source", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--license", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.validation_percent <= 50:
        parser.error("--validation-percent must be in 1..50")
    names = {args.input_split, args.train_output, args.validation_output}
    if len(names) != 3:
        parser.error("input, train output, and validation output must differ")

    cache_dir = args.cache_dir.resolve()
    input_root = cache_dir / args.input_split.replace(".", "_")
    input_manifest = input_root / "manifest.jsonl"
    if not input_manifest.is_file():
        parser.error(f"missing input manifest: {input_manifest}")

    outputs = {
        "train": cache_dir / args.train_output.replace(".", "_") / "manifest.jsonl",
        "validation": cache_dir
        / args.validation_output.replace(".", "_")
        / "manifest.jsonl",
    }
    for output in outputs.values():
        if output.exists() and not args.overwrite:
            parser.error(f"refusing to replace {output}; pass --overwrite")
        output.parent.mkdir(parents=True, exist_ok=True)

    handles = {}
    temporary = {}
    counts = {"train": 0, "validation": 0}
    seconds = {"train": 0.0, "validation": 0.0}
    try:
        for partition, output in outputs.items():
            tmp = output.with_name(f".{output.name}.{os.getpid()}.tmp")
            temporary[partition] = tmp
            handles[partition] = tmp.open("w")

        seen_ids: set[str] = set()
        for line_number, line in enumerate(input_manifest.read_text().splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            item_id = str(row["id"])
            if item_id in seen_ids:
                raise RuntimeError(f"duplicate id at line {line_number}: {item_id}")
            seen_ids.add(item_id)
            source_feature = (input_root / row["feature"]).resolve()
            if not source_feature.is_file():
                raise RuntimeError(
                    f"missing feature at line {line_number}: {source_feature}"
                )
            partition = (
                "validation"
                if _is_validation(f"{args.source}:{item_id}", args.validation_percent)
                else "train"
            )
            output_root = outputs[partition].parent
            normalized = dict(row)
            normalized.update(
                {
                    "feature": os.path.relpath(source_feature, output_root),
                    "split": (
                        args.validation_output
                        if partition == "validation"
                        else args.train_output
                    ),
                    "source": args.source,
                    "dataset": args.dataset,
                    "dataset_config": args.config,
                    "dataset_split": args.dataset_split,
                    "license": args.license,
                    "partition": partition,
                }
            )
            normalized.pop("licence", None)
            handles[partition].write(json.dumps(normalized, ensure_ascii=False) + "\n")
            counts[partition] += 1
            seconds[partition] += float(row.get("seconds", 0.0))
    finally:
        for handle in handles.values():
            handle.close()

    for partition, output in outputs.items():
        temporary[partition].replace(output)
    print(
        json.dumps(
            {
                "input": str(input_manifest),
                "counts": counts,
                "hours": {key: value / 3600 for key, value in seconds.items()},
                "outputs": {key: str(value) for key, value in outputs.items()},
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
