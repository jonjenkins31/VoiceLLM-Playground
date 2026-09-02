#!/usr/bin/env python3
"""Train the one audio adapter with a training-only Gemma-token CTC loss.

The deployed checkpoint remains a single affine 4096 -> 2560 adapter.  CTC is
only an auxiliary training signal: it forces the 10 Hz audio vectors to retain
monotonic transcript-token identity instead of relying solely on Gemma's
teacher-forced continuation loss.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from train_audio_adapter import (
    GEMMA_MLX,
    IN_DIM,
    OUT_DIM,
    WORK,
    _manifest_examples_many,
    save_adapter,
)


def load_token_rows(model: Path, token_ids: list[int]) -> np.ndarray:
    """Dequantize only requested rows from MLX's tied token table on CPU."""
    import mlx.core as mx
    from safetensors import safe_open

    weights = model / "model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as tensors:
        prefix = "language_model.model.embed_tokens"
        packed = tensors.get_tensor(f"{prefix}.weight")[token_ids]
        scales = tensors.get_tensor(f"{prefix}.scales")[token_ids].float()
        biases = tensors.get_tensor(f"{prefix}.biases")[token_ids].float()
    values = mx.dequantize(
        mx.array(packed.numpy()),
        mx.array(scales.numpy()),
        mx.array(biases.numpy()),
        group_size=64,
        bits=4,
        mode="affine",
        dtype=mx.float32,
        stream=mx.cpu,
    )
    return np.asarray(values, dtype=np.float32)


def required_ctc_frames(token_ids: list[int]) -> int:
    repeats = sum(a == b for a, b in zip(token_ids, token_ids[1:]))
    return len(token_ids) + repeats


def ctc_loss_single(log_probs, targets, blank: int = 0):
    """Differentiable CTC forward algorithm for one sequence.

    PyTorch does not currently ship ``aten::_ctc_loss`` for MPS.  This
    vectorizes over the extended target states and loops only over time, using
    ordinary Metal-supported logaddexp/logsumexp operations.
    """
    import torch

    target_values = targets.tolist()
    labels = [blank]
    for token in target_values:
        labels.extend((token, blank))
    labels = torch.tensor(labels, dtype=torch.long, device=log_probs.device)
    states = len(labels)
    # A finite log-zero avoids undefined gradients from logsumexp(-inf, ...)
    # in currently shipped MPS kernels while remaining far below real logits.
    negative = torch.full(
        (states,), -1.0e4, dtype=log_probs.dtype, device=log_probs.device
    )
    alpha = torch.cat(
        (
            log_probs[0, blank].reshape(1),
            log_probs[0, labels[1]].reshape(1),
            negative[2:],
        )
    )
    skip_allowed = torch.zeros(states, dtype=torch.bool, device=log_probs.device)
    if states > 2:
        skip_allowed[2:] = (labels[2:] != blank) & (labels[2:] != labels[:-2])
    for frame in range(1, log_probs.shape[0]):
        step_one = torch.cat((negative[:1], alpha[:-1]))
        step_two = torch.cat((negative[:2], alpha[:-2]))
        step_two = torch.where(skip_allowed, step_two, negative)
        transitions = torch.logsumexp(
            torch.stack((alpha, step_one, step_two), dim=0), dim=0
        )
        alpha = log_probs[frame].index_select(0, labels) + transitions
    return -torch.logsumexp(alpha[-2:], dim=0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache-dir", type=Path, default=WORK / "cache")
    parser.add_argument(
        "--train-split",
        default="train.100,train_librispeech_other,train_fleurs,train_voxpopuli",
    )
    parser.add_argument("--model", type=Path, default=GEMMA_MLX)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--anchor-weight", type=float, default=0.05)
    parser.add_argument("--negative-tokens", type=int, default=256)
    parser.add_argument("--logit-scale", type=float, default=20.0)
    parser.add_argument("--max-target-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()

    if args.max_steps <= 0 or args.save_every <= 0:
        raise ValueError("step counts must be positive")
    if args.learning_rate <= 0 or args.anchor_weight < 0:
        raise ValueError("learning rate must be positive and anchor weight non-negative")

    import torch
    import torch.nn.functional as functional
    from transformers import AutoTokenizer

    rows = _manifest_examples_many(args.cache_dir, args.train_split)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    encoded_rows = []
    used_ids: set[int] = set()
    skipped_length = 0
    for row in rows:
        ids = tokenizer.encode(row["text"], add_special_tokens=False)[
            : args.max_target_tokens
        ]
        frames = int(np.load(row["feature"], mmap_mode="r").shape[0])
        if not ids or required_ctc_frames(ids) > frames:
            skipped_length += 1
            continue
        encoded_rows.append((row, ids))
        used_ids.update(ids)
    if not encoded_rows:
        raise RuntimeError("no CTC-compatible training rows")

    rng = random.Random(args.seed)
    vocab_size = int(tokenizer.vocab_size)
    negatives = set()
    while len(negatives) < args.negative_tokens:
        candidate = rng.randrange(vocab_size)
        if candidate not in used_ids:
            negatives.add(candidate)
    all_ids = sorted(used_ids | negatives)
    id_to_row = {token_id: index for index, token_id in enumerate(all_ids)}
    print(
        f"rows={len(encoded_rows)}, skipped_ctc_length={skipped_length}, "
        f"token_rows={len(all_ids)}",
        flush=True,
    )
    embeddings = load_token_rows(args.model, all_ids)

    with np.load(args.resume, allow_pickle=False) as saved:
        initial_weight = saved["weight"].astype(np.float32)
        initial_bias = saved["bias"].astype(np.float32)
    if initial_weight.shape != (OUT_DIM, IN_DIM) or initial_bias.shape != (OUT_DIM,):
        raise ValueError("resume checkpoint has incompatible adapter shapes")

    device = torch.device(args.device)
    weight = torch.nn.Parameter(torch.from_numpy(initial_weight).to(device))
    bias = torch.nn.Parameter(torch.from_numpy(initial_bias).to(device))
    blank_logit = torch.nn.Parameter(torch.tensor(0.0, device=device))
    base_weight = torch.from_numpy(initial_weight).to(device)
    base_bias = torch.from_numpy(initial_bias).to(device)
    token_table = functional.normalize(torch.from_numpy(embeddings).to(device), dim=-1)
    negative_rows = [id_to_row[token_id] for token_id in sorted(negatives)]
    optimizer = torch.optim.AdamW(
        [weight, bias, blank_logit], lr=args.learning_rate, weight_decay=0.0
    )

    order = list(range(len(encoded_rows)))
    rng.shuffle(order)
    started = time.monotonic()
    losses = []
    for step in range(1, args.max_steps + 1):
        if step > len(order):
            rng.shuffle(order)
        row, transcript_ids = encoded_rows[order[(step - 1) % len(order)]]
        features = torch.from_numpy(
            np.load(row["feature"]).astype(np.float32)
        ).to(device)
        output = functional.linear(features, weight, bias)
        with torch.no_grad():
            anchor = functional.linear(features, base_weight, base_bias)

        target_unique = list(dict.fromkeys(transcript_ids))
        class_token_ids = target_unique + [
            all_ids[index]
            for index in negative_rows
            if all_ids[index] not in set(target_unique)
        ]
        class_rows = torch.tensor(
            [id_to_row[token_id] for token_id in class_token_ids],
            dtype=torch.long,
            device=device,
        )
        candidates = token_table.index_select(0, class_rows)
        similarities = args.logit_scale * (
            functional.normalize(output, dim=-1) @ candidates.T
        )
        logits = torch.cat(
            [blank_logit.expand(len(output), 1), similarities], dim=-1
        )
        class_map = {token_id: index + 1 for index, token_id in enumerate(class_token_ids)}
        targets = torch.tensor(
            [class_map[token_id] for token_id in transcript_ids],
            dtype=torch.long,
            device=device,
        )
        ctc = ctc_loss_single(logits.log_softmax(-1), targets, blank=0) / len(
            targets
        )
        relative_drift = functional.mse_loss(output, anchor) / (
            torch.mean(anchor.square()) + 1e-8
        )
        loss = ctc + args.anchor_weight * relative_drift
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"non-finite CTC objective at step {step}: "
                f"ctc={float(ctc.detach().cpu())}, "
                f"drift={float(relative_drift.detach().cpu())}"
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [weight, bias, blank_logit], max_norm=1.0
        )
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(
                f"non-finite adapter gradient at step {step}"
            )
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

        if step == 1 or step % args.save_every == 0 or step == args.max_steps:
            snapshot = args.output.with_name(
                f"{args.output.stem}.step{step:06d}{args.output.suffix}"
            )
            metadata = {
                "step": step,
                "learning_rate": args.learning_rate,
                "ctc_auxiliary": True,
                "ctc_logit_scale": args.logit_scale,
                "ctc_negative_tokens": args.negative_tokens,
                "ctc_anchor_weight": args.anchor_weight,
                "ctc_blank_logit": float(blank_logit.detach().cpu()),
                "ctc_loss": float(ctc.detach().cpu()),
                "relative_anchor_drift": float(relative_drift.detach().cpu()),
                "gradient_norm_before_clip": float(grad_norm.detach().cpu()),
                "training_sources": args.train_split,
                "resume": str(args.resume),
            }
            current_weight = weight.detach().cpu().numpy()
            current_bias = bias.detach().cpu().numpy()
            save_adapter(args.output, current_weight, current_bias, **metadata)
            save_adapter(snapshot, current_weight, current_bias, **metadata)
            print(
                f"step {step}/{args.max_steps} loss={losses[-1]:.4f} "
                f"ctc={float(ctc.detach().cpu()):.4f} "
                f"drift={float(relative_drift.detach().cpu()):.6f} "
                f"grad={float(grad_norm.detach().cpu()):.3f} "
                f"elapsed={time.monotonic() - started:.1f}s",
                flush=True,
            )

    print(json.dumps({"loss_mean": sum(losses) / len(losses)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
