#!/usr/bin/env python3
"""Merge only the strongest per-output delta entries into one affine adapter."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from train_audio_adapter import OUT_DIM, IN_DIM, save_adapter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--keep-fraction", type=float, required=True)
    parser.add_argument(
        "--bias-alpha",
        type=float,
        default=None,
        help="candidate bias contribution; defaults to --keep-fraction",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0.0 < args.keep_fraction <= 1.0:
        raise ValueError("--keep-fraction must be in (0, 1]")
    bias_alpha = args.keep_fraction if args.bias_alpha is None else args.bias_alpha
    if not 0.0 <= bias_alpha <= 1.0:
        raise ValueError("--bias-alpha must be in [0, 1]")

    with np.load(args.base, allow_pickle=False) as saved:
        base_weight = saved["weight"].astype(np.float32)
        base_bias = saved["bias"].astype(np.float32)
    with np.load(args.candidate, allow_pickle=False) as saved:
        candidate_weight = saved["weight"].astype(np.float32)
        candidate_bias = saved["bias"].astype(np.float32)
    if base_weight.shape != (OUT_DIM, IN_DIM) or candidate_weight.shape != (
        OUT_DIM,
        IN_DIM,
    ):
        raise ValueError("incompatible adapter weight shape")

    delta = candidate_weight - base_weight
    keep = max(1, round(IN_DIM * args.keep_fraction))
    if keep == IN_DIM:
        sparse_delta = delta
    else:
        threshold = np.partition(np.abs(delta), IN_DIM - keep, axis=1)[
            :, IN_DIM - keep
        ]
        sparse_delta = np.where(np.abs(delta) >= threshold[:, None], delta, 0.0)
    # Bias has only one value per output and cannot be meaningfully sparsified
    # within a row, so scale it by the retained weight fraction.
    bias = base_bias + np.float32(bias_alpha) * (
        candidate_bias - base_bias
    )
    weight = base_weight + sparse_delta
    retained = float(np.count_nonzero(sparse_delta) / sparse_delta.size)
    save_adapter(
        args.output,
        weight,
        bias,
        merge_base=str(args.base.resolve()),
        merge_candidate=str(args.candidate.resolve()),
        merge_method="per_output_top_absolute_delta",
        requested_keep_fraction=args.keep_fraction,
        actual_keep_fraction=retained,
        bias_alpha=bias_alpha,
    )
    print(
        f"wrote {args.output}; requested={args.keep_fraction:g}, "
        f"actual={retained:.6f}, per_output_kept={keep}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
