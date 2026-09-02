#!/usr/bin/env python3
"""Retarget an MLX-trained audio adapter to Gemma's GGUF embedding geometry.

The transcript checkpoint is trained through a frozen MLX Gemma, rather than
against individual token rows.  Consequently this script deliberately learns
only the well-supported, per-coordinate affine calibration between the two
dequantized embedding tables.  It then composes that calibration into linear2:

    gguf_audio = scale * (weight @ cached_feature + bias) + offset

No cached audio features are changed.  A held-out row split reports whether
the calibration improves table agreement before the candidate is exported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


DEFAULT_GGUF = (
    Path.home()
    / ".lmstudio/models/lmstudio-community/gemma-4-E4B-it-GGUF/"
    / "gemma-4-E4B-it-Q4_K_M.gguf"
)
DEFAULT_MLX = Path.home() / "models/gemma-4-E4B-it-4bit-mlx/model.safetensors"
DEFAULT_ADAPTER = Path.home() / "models/gemma-audio-adapter/adapter_trained_1k.npz"
DEFAULT_OUTPUT = Path.home() / "models/gemma-audio-adapter/adapter_trained_1k_gguf.npz"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stats(values: np.ndarray) -> dict[str, float]:
    return {
        "min": float(values.min()),
        "p1": float(np.percentile(values, 1)),
        "median": float(np.median(values)),
        "mean": float(values.mean()),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max()),
    }


def _dequantize_mlx_4bit(packed, scales, biases, start: int, end: int) -> np.ndarray:
    """CPU implementation of MLX affine 4-bit: scale * nibble + bias."""
    words = packed[start:end].numpy().astype(np.uint32, copy=False)
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    values = ((words[..., None] >> shifts) & 0xF).reshape(end - start, -1)
    scale = scales[start:end].float().numpy().astype(np.float32, copy=False)
    bias = biases[start:end].float().numpy().astype(np.float32, copy=False)
    groups = values.reshape(end - start, scale.shape[1], 64).astype(np.float32)
    return (groups * scale[..., None] + bias[..., None]).reshape(end - start, -1)


def _row_metrics(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, ...]:
    source_norm = np.linalg.norm(source, axis=1)
    target_norm = np.linalg.norm(target, axis=1)
    denom = np.maximum(source_norm * target_norm, 1e-12)
    cosine = np.einsum("ij,ij->i", source, target) / denom
    norm_ratio = source_norm / np.maximum(target_norm, 1e-12)
    relative_l2 = np.linalg.norm(source - target, axis=1) / np.maximum(target_norm, 1e-12)
    return cosine, norm_ratio, relative_l2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    parser.add_argument("--mlx", type=Path, default=DEFAULT_MLX)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=Path("gguf_retarget_report.json"))
    parser.add_argument("--chunk-rows", type=int, default=1024)
    parser.add_argument("--holdout-modulus", type=int, default=10)
    args = parser.parse_args()

    import torch
    from gguf import GGUFReader
    from gguf.quants import dequantize
    from safetensors import safe_open

    gguf_reader = GGUFReader(str(args.gguf), "r")
    gguf_tensor = next(t for t in gguf_reader.tensors if t.name == "token_embd.weight")
    with safe_open(str(args.mlx), framework="pt") as reader:
        packed = reader.get_tensor("language_model.model.embed_tokens.weight")
        scales = reader.get_tensor("language_model.model.embed_tokens.scales")
        biases = reader.get_tensor("language_model.model.embed_tokens.biases")

    rows = int(packed.shape[0])
    width = int(scales.shape[1] * 64)
    if tuple(gguf_tensor.shape) != (width, rows):
        raise ValueError(f"GGUF shape {tuple(gguf_tensor.shape)} != ({width}, {rows})")

    # Accumulate a coordinate-wise least-squares calibration on 90% of rows.
    count = 0
    sum_x = np.zeros(width, dtype=np.float64)
    sum_y = np.zeros(width, dtype=np.float64)
    sum_xx = np.zeros(width, dtype=np.float64)
    sum_xy = np.zeros(width, dtype=np.float64)
    for start in range(0, rows, args.chunk_rows):
        end = min(rows, start + args.chunk_rows)
        x = _dequantize_mlx_4bit(packed, scales, biases, start, end)
        y = dequantize(gguf_tensor.data[start:end], gguf_tensor.tensor_type).astype(
            np.float32, copy=False
        )
        row_ids = np.arange(start, end)
        train = row_ids % args.holdout_modulus != 0
        xt = x[train].astype(np.float64)
        yt = y[train].astype(np.float64)
        count += int(train.sum())
        sum_x += xt.sum(axis=0)
        sum_y += yt.sum(axis=0)
        sum_xx += np.einsum("ij,ij->j", xt, xt)
        sum_xy += np.einsum("ij,ij->j", xt, yt)
        if start == 0 or end == rows or end % (32 * args.chunk_rows) == 0:
            print(f"fit {end}/{rows} rows", flush=True)

    mean_x = sum_x / count
    mean_y = sum_y / count
    covariance = sum_xy - count * mean_x * mean_y
    variance = sum_xx - count * mean_x * mean_x
    scale = covariance / np.maximum(variance, 1e-12)
    offset = mean_y - scale * mean_x

    before_cos = []
    before_norm = []
    before_l2 = []
    after_cos = []
    after_norm = []
    after_l2 = []
    for start in range(0, rows, args.chunk_rows):
        end = min(rows, start + args.chunk_rows)
        row_ids = np.arange(start, end)
        holdout = row_ids % args.holdout_modulus == 0
        if not holdout.any():
            continue
        x = _dequantize_mlx_4bit(packed, scales, biases, start, end)[holdout]
        y = dequantize(gguf_tensor.data[start:end], gguf_tensor.tensor_type).astype(
            np.float32, copy=False
        )[holdout]
        calibrated = x * scale.astype(np.float32) + offset.astype(np.float32)
        metrics = _row_metrics(x, y)
        before_cos.append(metrics[0]); before_norm.append(metrics[1]); before_l2.append(metrics[2])
        metrics = _row_metrics(calibrated, y)
        after_cos.append(metrics[0]); after_norm.append(metrics[1]); after_l2.append(metrics[2])

    before = tuple(np.concatenate(parts) for parts in (before_cos, before_norm, before_l2))
    after = tuple(np.concatenate(parts) for parts in (after_cos, after_norm, after_l2))

    checkpoint = np.load(args.adapter)
    weight = checkpoint["weight"].astype(np.float32)
    bias = checkpoint["bias"].astype(np.float32)
    if weight.shape != (width, 4096) or bias.shape != (width,):
        raise ValueError(f"unexpected adapter shape {weight.shape}, {bias.shape}")
    new_weight = weight * scale.astype(np.float32)[:, None]
    new_bias = bias * scale.astype(np.float32) + offset.astype(np.float32)

    payload = {key: checkpoint[key] for key in checkpoint.files}
    payload.update(
        weight=new_weight,
        bias=new_bias,
        retarget_method=np.asarray("per_coordinate_affine_mlx4_to_gguf_q4_k_m"),
        retarget_source=np.asarray(str(args.adapter.resolve())),
        retarget_source_sha256=np.asarray(_sha256(args.adapter)),
        retarget_embedding_holdout_cosine_before=np.asarray(before[0].mean(), dtype=np.float32),
        retarget_embedding_holdout_cosine_after=np.asarray(after[0].mean(), dtype=np.float32),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **payload)

    report = {
        "format": "gemma-audio-adapter-gguf-retarget-v1",
        "source_adapter": str(args.adapter.resolve()),
        "source_sha256": _sha256(args.adapter),
        "candidate_adapter": str(args.output.resolve()),
        "candidate_sha256": _sha256(args.output),
        "gguf": str(args.gguf.resolve()),
        "mlx": str(args.mlx.resolve()),
        "fit_rows": count,
        "holdout_rows": int(before[0].size),
        "calibration": {
            "scale": _stats(scale),
            "offset": _stats(offset),
        },
        "holdout_before": {
            "cosine": _stats(before[0]),
            "norm_ratio": _stats(before[1]),
            "relative_l2": _stats(before[2]),
        },
        "holdout_after": {
            "cosine": _stats(after[0]),
            "norm_ratio": _stats(after[1]),
            "relative_l2": _stats(after[2]),
        },
        "promotion_rule": "promote only if native free-running held-out WER improves",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
