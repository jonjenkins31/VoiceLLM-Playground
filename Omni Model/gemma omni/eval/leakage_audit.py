#!/usr/bin/env python3
"""Refuse to benchmark on any clip this model was trained on.

A held-out number computed on training clips is not a weak result, it is a
false one, and it fails in the flattering direction — which is why it must be
checked mechanically rather than remembered. Both projects draw from the same
public corpora, so an id appearing in both a training manifest and an
evaluation split is entirely possible and completely silent.

This compares clip IDs, not file paths: the same LibriSpeech utterance cached
twice under different roots is the same utterance, and a path comparison
would miss it.

    python leakage_audit.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
from paths import CACHE, CHECKPOINTS, SHARED_DATA  # noqa: E402
MINE = CACHE
SHARED = SHARED_DATA

# every split the benchmark suite may evaluate on
EVAL_SPLITS = {
    "devclean64": "stock-whisper-medium-eval-v1/devclean",
    "mindsvox591": "stock-whisper-medium-eval-v1/mindsvox_validation",
    "trainother64": "stock-whisper-medium-expanded-v1/train_other_validation",
    "ami64": "stock-whisper-medium-expanded-v1/ami5_train_validation",
    "clean360val128": "stock-whisper-medium-clean360-v1/clean360_validation",
    "novelvox128": "stock-whisper-medium-voxpopuli33-v1/voxpopuli33_validation",
    "lockbox_test_clean": "stock-whisper-medium-lockbox-v1/test_clean_lockbox",
}


def ids_of(manifest: Path) -> set[str]:
    if not manifest.is_file():
        return set()
    out = set()
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rid = str(row.get("id", ""))
        # strip augmentation suffixes so "x-room3" still matches source "x"
        for marker in ("-room", "-aug", "-noise", "_room", "_aug"):
            if marker in rid:
                rid = rid.split(marker)[0]
        if rid:
            out.add(rid)
    return out


def main() -> int:
    train_ids: dict[str, set[str]] = {}
    for split in sorted(MINE.iterdir()) if MINE.is_dir() else []:
        m = split / "manifest.jsonl"
        if not m.is_file():
            continue
        # these are my own held-out sets, not training material
        if split.name in ("devclean", "validation", "mindsvox_validation"):
            continue
        ids = ids_of(m)
        if ids:
            train_ids[split.name] = ids
    everything = set().union(*train_ids.values()) if train_ids else set()
    print(f"my training pool: {len(train_ids)} splits, "
          f"{len(everything)} distinct clip ids\n")

    clean = True
    for gate, rel in EVAL_SPLITS.items():
        ids = ids_of(SHARED / rel / "manifest.jsonl")
        if not ids:
            print(f"  {gate:20s} MISSING ({rel})")
            continue
        overlap = ids & everything
        if overlap:
            clean = False
            where = [s for s, v in train_ids.items() if v & overlap]
            sample = sorted(overlap)[:3]
            print(f"  {gate:20s} LEAK {len(overlap)}/{len(ids)} clips "
                  f"({100*len(overlap)/len(ids):.1f}%) via {where} e.g. {sample}")
        else:
            print(f"  {gate:20s} clean  ({len(ids)} clips, no overlap)")

    print("\n" + ("AUDIT PASS — no evaluation clip appears in training"
                  if clean else
                  "AUDIT FAIL — leaked gates above must not be quoted as held-out"))
    return 0 if clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
