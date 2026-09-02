#!/usr/bin/env python3
"""Train the perception heads on a FROZEN trunk. Transcription cannot regress.

Only the three head matrices (2048->1 each, ~6k params total) receive
gradients; the trunk that produces Gemma's audio embeddings is frozen, so this
stage is incapable of changing transcription quality. That is deliberate — it
makes the regression test after it a formality rather than a risk, and it
means heads can be retrained freely later without re-validating WER.

Labels come from synthetic two-speaker mixes (make_overlap_data.py) where
every frame's speaker, overlap and turn boundary is known exactly.

    python train_heads.py --split overlap_train --steps 3000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
from paths import CACHE, CHECKPOINTS  # noqa: E402
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT))
from streaming_adapter import (build_streaming_adapter, save_streaming,  # noqa: E402
                               HEADS, ENC_DIM, SPEAKER_CLASSES)

OUT_DIR = CHECKPOINTS


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="overlap_train")
    ap.add_argument("--keypoint",
                    default=str(OUT_DIR / "KEYPOINT_ctx41M_93h_3.23pct.npz"))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--save", default="adapter_streaming_heads.npz")
    ap.add_argument("--force-gpu", action="store_true")
    args = ap.parse_args()

    from gpu_guard import refuse_gpu_contention
    refuse_gpu_contention(args.force_gpu)

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    rows = [json.loads(l) for l in
            (CACHE / args.split / "manifest.jsonl").read_text().splitlines()
            if l.strip()]
    rows = [r for r in rows if r.get("feature")]
    if not rows:
        raise SystemExit(f"{args.split} has no precomputed features")
    print(f"{len(rows)} labelled mixes", flush=True)

    with np.load(args.keypoint, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    hidden = int(arrays.get("hidden", [2048])[0])
    adapter = build_streaming_adapter(hidden, arrays=arrays, causal=True)

    # freeze everything, then unfreeze ONLY the heads
    adapter.freeze()
    for name in HEADS:
        getattr(adapter, f"head_{name}").unfreeze()
    adapter.self_proj.unfreeze()   # learn to discount the agent's own voice
    adapter.head_speaker_id.unfreeze()   # per-frame identity, where available
    trainable = sum(v.size for k, v in tree_flatten(adapter.trainable_parameters()))
    total = sum(v.size for k, v in tree_flatten(adapter.parameters()))
    print(f"trainable {trainable:,} / {total:,} params "
          f"({100*trainable/total:.3f}%) — trunk frozen", flush=True)

    optimizer = optim.AdamW(learning_rate=args.lr)

    def loss_fn(module, feat, labels):
        # feed the agent's own playback state, exactly as the runtime will
        self_flag = labels.get("self_speech")
        _, logits = module.perceive(mx.array(feat), self_speech=self_flag)
        n = logits["overlap"].shape[0]
        total_loss = mx.array(0.0)
        # IDENTITY, when the corpus knows it. Cross-entropy over 4 classes
        # carries strictly more signal than the binary change target, and the
        # change signal is derived from it at inference rather than learned.
        idx = labels.get("speaker_index")
        if idx is not None:
            y = mx.array(np.asarray(idx[:n], dtype=np.int32))
            if y.shape[0] < n:
                y = mx.concatenate([y, mx.zeros(n - y.shape[0], dtype=mx.int32)])
            z = logits["speaker_id"][:y.shape[0]]
            lse = mx.logsumexp(z, axis=-1)
            picked = mx.take_along_axis(z, y[:, None], axis=-1)[:, 0]
            total_loss = total_loss + mx.mean(lse - picked)
        for name in HEADS:
            y = mx.array(labels[name][:n], dtype=mx.float32)
            if y.shape[0] < n:
                y = mx.concatenate([y, mx.zeros(n - y.shape[0])])
            z = logits[name]
            # positives are rare (a change is 1 frame in ~100); weight them
            pos_w = 20.0 if name != "overlap" else 3.0
            w = 1.0 + (pos_w - 1.0) * y
            bce = mx.logaddexp(mx.zeros_like(z), z) - y * z
            total_loss = total_loss + mx.mean(w * bce)
        return total_loss

    lg = nn.value_and_grad(adapter, loss_fn)
    rng = np.random.default_rng(0)
    losses, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        row = rows[int(rng.integers(len(rows)))]
        feat = np.load(row["feature"]).astype(np.float32)
        loss, grads = lg(adapter, feat, row)
        optimizer.update(adapter, grads)
        mx.eval(adapter.parameters(), optimizer.state)
        losses.append(float(loss))
        if step % args.log_every == 0 or step == 1:
            print(f"step {step:5d}  loss {float(loss):.4f}  "
                  f"recent {np.mean(losses[-args.log_every:]):.4f}  "
                  f"{(time.time()-t0)/step:.2f}s/step", flush=True)

    save_streaming(OUT_DIR / args.save, adapter, hidden)
    print(f"saved {OUT_DIR / args.save}", flush=True)

    # quick quality read on held-out-ish rows
    hits = {h: [0, 0] for h in HEADS}
    for row in rows[: min(200, len(rows))]:
        feat = np.load(row["feature"]).astype(np.float32)
        _, logits = adapter.perceive(mx.array(feat),
                                     self_speech=row.get("self_speech"))
        for h in HEADS:
            n = logits[h].shape[0]
            y = np.array(row[h][:n])
            p = (np.array(logits[h]) > 0).astype(int)[: len(y)]
            hits[h][0] += int((p == y).sum()); hits[h][1] += len(y)
    for h in HEADS:
        c, t = hits[h]
        print(f"  {h:15s} frame accuracy {100*c/max(1,t):.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
