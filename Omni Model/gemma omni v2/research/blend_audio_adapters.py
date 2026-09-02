#!/usr/bin/env python3
"""Interpolate two compatible audio-to-Gemma adapter checkpoints.

For affine adapters, blending weights and biases is exactly equivalent to
blending their output embeddings for every cached audio frame.  The utility is
deliberately standalone so acceptance candidates can be reproduced without a
training process or project imports.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np


EXPECTED_WEIGHT = (2560, 4096)
EXPECTED_BIAS = (2560,)


def load_linear(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as checkpoint:
        if "residual_down_weight" in checkpoint:
            raise ValueError(
                f"{path} contains a nonlinear residual; only affine checkpoints "
                "can be interpolated exactly"
            )
        weight = checkpoint["weight"].astype(np.float32)
        bias = checkpoint["bias"].astype(np.float32)
    if weight.shape != EXPECTED_WEIGHT or bias.shape != EXPECTED_BIAS:
        raise ValueError(
            f"bad adapter shapes in {path}: weight={weight.shape}, bias={bias.shape}"
        )
    return weight, bias


def atomic_save(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            np.savez(handle, **payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument(
        "--alpha",
        type=float,
        required=True,
        help="candidate contribution in [0, 1]; output=(1-alpha)*base+alpha*candidate",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("--alpha must be in [0, 1]")
    base_weight, base_bias = load_linear(args.base)
    candidate_weight, candidate_bias = load_linear(args.candidate)
    alpha = np.float32(args.alpha)
    weight = base_weight + alpha * (candidate_weight - base_weight)
    bias = base_bias + alpha * (candidate_bias - base_bias)
    atomic_save(
        args.output,
        {
            "weight": weight.astype(np.float32),
            "bias": bias.astype(np.float32),
            "format_version": np.array(1, dtype=np.int32),
            "input_boundary": np.array(
                "avgpool5(relu(audio_projector.linear1(APM)))"
            ),
            "native_input_scale": np.array(1.0, dtype=np.float32),
            "blend_base": np.array(str(args.base.resolve())),
            "blend_candidate": np.array(str(args.candidate.resolve())),
            "blend_alpha": alpha,
        },
    )
    rms_delta = float(np.sqrt(np.mean(np.square(weight - base_weight))))
    print(f"wrote {args.output}")
    print(f"alpha={args.alpha:g}, weight_rms_delta_from_base={rms_delta:.8f}")


if __name__ == "__main__":
    main()
