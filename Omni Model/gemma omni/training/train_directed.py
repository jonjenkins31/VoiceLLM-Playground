#!/usr/bin/env python3
"""Train the `directed` head: was this turn aimed at the agent?

Only the head trains — 2049 parameters against a frozen trunk — so this cannot
move transcription, and the regression test after it is a formality by
construction rather than by luck.

## What is actually being measured

In-domain accuracy on the balanced device/human split is nearly worthless on
its own: the device half is all banking and the human half is all meetings, so
a head can score well by learning vocabulary. The reported number that decides
whether this works is CROSS-DOMAIN — spoken questions from cases12 ("what is
the capital of France?"), which are device-directed and contain no banking at
all. A head that learned directedness transfers; one that learned banking
words collapses there while still looking excellent in-domain.

## The operating point is not 0.5

The two errors are not equally bad. A false wake means the agent interrupts a
conversation it was not part of, which is the behaviour that makes people turn
an assistant off. A miss means the user repeats themselves, or says the wake
phrase, which still works. So the threshold is chosen for PRECISION on the
device class, and the sweep below reports precision at each point rather than
picking by accuracy.

    python training/train_directed.py --steps 4000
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
sys.path.insert(0, str(ROOT))
from paths import CACHE, CHECKPOINTS  # noqa: E402


def load_split(name: str):
    m = CACHE / name / "manifest.jsonl"
    if not m.is_file():
        raise SystemExit(f"missing {m} — run build_addressee_data.py first")
    return [json.loads(l) for l in m.read_text().splitlines() if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="addressee")
    ap.add_argument("--keypoint",
                    default=str(CHECKPOINTS / "adapter_final_heads.npz"))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--holdout", type=int, default=800)
    ap.add_argument("--save", default="adapter_directed.npz")
    ap.add_argument("--force-gpu", action="store_true")
    args = ap.parse_args()

    from gpu_guard import refuse_gpu_contention
    refuse_gpu_contention(args.force_gpu)

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from streaming_adapter import build_streaming_adapter, save_streaming, directed_score

    rows = load_split(args.split)
    ckpt = Path(args.keypoint)
    if not ckpt.is_file():
        cands = sorted(CHECKPOINTS.glob("adapter_*heads*.npz")) or \
            sorted(CHECKPOINTS.glob("KEYPOINT_*.npz"))
        if not cands:
            raise SystemExit("no checkpoint to start from")
        ckpt = cands[-1]
    print(f"trunk: {ckpt.name}\n{len(rows)} labelled clips", flush=True)

    with np.load(ckpt, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    hidden = int(arrays.get("hidden", [2048])[0])
    adapter = build_streaming_adapter(hidden, arrays=arrays, causal=True)

    adapter.freeze()
    adapter.head_directed.unfreeze()
    n_train = sum(v.size for _, v in tree_flatten(adapter.trainable_parameters()))
    n_all = sum(v.size for _, v in tree_flatten(adapter.parameters()))
    print(f"trainable {n_train:,} / {n_all:,} ({100*n_train/n_all:.4f}%) — "
          f"transcription cannot move", flush=True)

    holdout, train = rows[-args.holdout:], rows[:-args.holdout]
    opt = optim.AdamW(learning_rate=args.lr)

    def loss_fn(module, feat, label):
        _, lg = module.perceive(mx.array(feat))
        z = lg["directed"]
        y = mx.full(z.shape, float(label))
        return mx.mean(mx.logaddexp(mx.zeros_like(z), z) - y * z)

    lg_fn = nn.value_and_grad(adapter, loss_fn)
    rng = np.random.default_rng(0)
    losses, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        r = train[int(rng.integers(len(train)))]
        feat = np.load(r["feature"]).astype(np.float32)
        loss, grads = lg_fn(adapter, feat, r["directed"])
        opt.update(adapter, grads)
        mx.eval(adapter.parameters(), opt.state)
        losses.append(float(loss))
        if step % 500 == 0 or step == 1:
            print(f"step {step:5d}  loss {np.mean(losses[-500:]):.4f}  "
                  f"{(time.time()-t0)/step:.2f}s/step", flush=True)

    save_streaming(CHECKPOINTS / args.save, adapter, hidden)
    print(f"saved {args.save}", flush=True)

    def score_all(items):
        out = []
        for r in items:
            feat = np.load(r["feature"]).astype(np.float32)
            _, lg = adapter.perceive(mx.array(feat))
            out.append(directed_score(lg["directed"]))
        return np.array(out)

    print("\n=== in-domain holdout (banking vs meetings) ===")
    s = score_all(holdout)
    y = np.array([r["directed"] for r in holdout])
    print(f"{'thresh':>7} {'precision':>10} {'recall':>8} {'acc':>7}")
    best = None
    for t in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
        p = (s > t).astype(int)
        tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
        fn = int(((p == 0) & (y == 1)).sum())
        prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
        acc = float((p == y).mean())
        print(f"{t:7.1f} {100*prec:9.1f}% {100*rec:7.1f}% {100*acc:6.1f}%")
        # precision-first: a false wake is worse than a miss
        if prec >= 0.95 and best is None:
            best = t
    chosen = best if best is not None else 1.0
    print(f"\nchosen threshold {chosen} (first point at >=95% precision)")

    # THE test: device-directed speech from a completely different domain
    cases = Path.home()/"GITHUB/jaeger_agent_omni/research/cases12"
    if (cases/"cases.json").is_file():
        import soundfile as sf
        import gemmaomni_adapter as ca
        front = ca.StockWhisperFrontEnd(device="mps")
        hits = 0
        vals = []
        meta = json.loads((cases/"cases.json").read_text())
        for c in meta:
            wav = cases/f"{c['key']}.wav"
            if not wav.is_file():
                continue
            pcm, _ = sf.read(wav, dtype="float32")
            if pcm.ndim > 1:
                pcm = pcm[:, 0]
            _, lg = adapter.perceive(mx.array(front(pcm)))
            v = directed_score(lg["directed"])
            vals.append(v)
            hits += int(v > chosen)
        print(f"\n=== CROSS-DOMAIN: cases12 spoken questions (no banking) ===")
        print(f"  {hits}/{len(vals)} scored as device-directed at threshold {chosen}")
        print(f"  mean score {np.mean(vals):+.2f}  (device should be positive)")
        print("  This is the number that separates 'learned directedness' from "
              "'learned banking vocabulary'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
