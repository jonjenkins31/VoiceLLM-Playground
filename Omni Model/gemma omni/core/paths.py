#!/usr/bin/env python3
"""One place that decides what lives in the repo and what is shared.

The split is by AUDIENCE, not by size:

  SHARED  — anything another effort on this machine could reuse: corpora,
            annotations, encoded features, synthesised training sets. Hoarding
            these inside one model's folder forces the next person to
            re-download or re-encode work that already exists, and encoded
            features are expensive precisely because they are reusable.

  REPO    — anything that only means something for THIS model: trained
            adapters, node manifests, benchmark results, code, docs. These are
            claims about GemmaOmni specifically and belong with it.

Keeping the decision in one file means relocating data is a one-line change
rather than a hunt through twenty scripts, which is how paths drift out of
sync in the first place.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # the GemmaOmni model
SHARED_DATA = Path(os.environ.get(
    "JAEGER_SHARED_DATA", Path.home() / "models/jaeger-training-data"))

# shared: reusable by any effort on this machine
CACHE = SHARED_DATA / "gemmaomni-cache-v1"             # our encoded features
AMI_ANNOTATIONS = SHARED_DATA / "ami-annotations-v1"   # AMI word timings
AMI_AUDIO = Path.home() / "datasets/ami"               # AMI Mix-Headset wavs

# repo: specific to this model
CHECKPOINTS = ROOT / "checkpoints"
RESULTS = ROOT / "benchmark_results"
NODES = ROOT / "nodes"


def describe() -> str:
    lines = ["shared (reusable by others):"]
    for name in ("SHARED_DATA", "CACHE", "AMI_ANNOTATIONS", "AMI_AUDIO"):
        p = globals()[name]
        lines.append(f"  {name:16s} {p}  {'exists' if p.exists() else 'MISSING'}")
    lines.append("repo (this model only):")
    for name in ("CHECKPOINTS", "RESULTS", "NODES"):
        p = globals()[name]
        lines.append(f"  {name:16s} {p}  {'exists' if p.exists() else 'MISSING'}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())
