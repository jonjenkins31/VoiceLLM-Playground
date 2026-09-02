#!/usr/bin/env python3
"""Blend two checkpoints by weighted parameter average ("model soup").

The parallel effort took OUR 41M checkpoint, interpolated 10% toward their
room-continuation model, and reached 3.97% on an untouched 51,311-word
lockbox. That is a real result obtained with no training at all, and it
applies directly to a problem we have: round 1 improved meetings by 7.6 points
and regressed read speech by 3.4. Those two abilities live in two checkpoints.
Averaging them costs one matrix add per parameter.

Why it works at all: fine-tuning from a shared initialisation tends to stay in
one loss basin, so points between the two endpoints are usually also low-loss,
and the blend can inherit strengths that neither endpoint has alone. It is not
guaranteed — that is why this emits a SWEEP for evaluation rather than a
single blessed answer.

Only float parameters are blended. Metadata (arch tag, hidden size) is copied
from the base, and a shape mismatch is a hard error rather than a silent skip:
two checkpoints of different architectures must not be averaged.

    python training/interpolate_checkpoints.py \\
        --a checkpoints/KEYPOINT_stream_bargein_3.136pct.npz \\
        --b checkpoints/adapter_balanced.step004000.npz \\
        --alphas 0.15,0.30,0.50,0.70
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
from paths import CHECKPOINTS  # noqa: E402

META = {"arch", "hidden", "causal"}


def load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def blend(a: dict, b: dict, alpha: float) -> dict:
    """(1-alpha)*A + alpha*B over every float tensor they share."""
    out, skipped = {}, []
    for k, va in a.items():
        if k in META:
            out[k] = va
            continue
        vb = b.get(k)
        if vb is None:
            out[k] = va                      # B lacks it (e.g. a newer head)
            skipped.append(k)
            continue
        if va.shape != vb.shape:
            raise SystemExit(
                f"shape mismatch for {k}: {va.shape} vs {vb.shape}. These are "
                f"different architectures; averaging them is meaningless.")
        if va.dtype.kind != "f":
            out[k] = va
            continue
        out[k] = ((1.0 - alpha) * va.astype(np.float64)
                  + alpha * vb.astype(np.float64)).astype(va.dtype)
    # parameters only in B are added untouched, so a head trained later survives
    for k, vb in b.items():
        if k not in out:
            out[k] = vb
    return out, skipped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", required=True, type=Path, help="endpoint A (alpha=0)")
    ap.add_argument("--b", required=True, type=Path, help="endpoint B (alpha=1)")
    ap.add_argument("--alphas", default="0.15,0.30,0.50,0.70")
    ap.add_argument("--prefix", default="soup")
    args = ap.parse_args()

    a, b = load(args.a), load(args.b)
    print(f"A {args.a.name}: {len(a)} arrays")
    print(f"B {args.b.name}: {len(b)} arrays")
    shared = sum(1 for k in a if k in b and k not in META)
    print(f"blendable tensors: {shared}")

    made = []
    for alpha in [float(x) for x in args.alphas.split(",")]:
        out, skipped = blend(a, b, alpha)
        path = CHECKPOINTS / f"{args.prefix}_a{int(alpha*100):03d}.npz"
        np.savez(path, **out)
        made.append(path)
        note = f" ({len(skipped)} A-only tensors kept)" if skipped else ""
        print(f"  alpha {alpha:4.2f} -> {path.name}{note}")

    # a sanity check that costs nothing: the blend must actually differ from
    # both endpoints, or the arithmetic silently did nothing
    mid = load(made[len(made) // 2])
    key = next(k for k in a if k not in META and a[k].dtype.kind == "f"
               and k in b and not np.array_equal(a[k], b[k]))
    da = float(np.abs(mid[key] - a[key]).mean())
    db = float(np.abs(mid[key] - b[key]).mean())
    print(f"\nsanity on {key}: mean |blend-A| {da:.3e}, |blend-B| {db:.3e}")
    if da == 0.0 or db == 0.0:
        raise SystemExit("blend equals an endpoint — interpolation did nothing")
    print("blends differ from both endpoints, as they must")
    print(f"\n{len(made)} checkpoints written. They are UNEVALUATED: a soup can "
          f"be worse than both parents, so each needs a benchmark run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
