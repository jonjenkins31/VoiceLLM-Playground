#!/usr/bin/env python3
"""SELF-CONTAINED trainer for the context adapter (41M, attention over frames).

Why a separate file: two agents actively edit the shared trainers and we
clobbered each other's changes inside one minute (their `--architecture`
registry overwrote my `make_adapter` wiring mid-write). Per the repo's own
philosophy, this file duplicates the little it needs and shares NOTHING
writable. It reads the shared feature caches and `mlx_audio_streaming`
constants (stable), and writes only `adapter_ctx_*` checkpoints.

The adapter: v1 translates each pooled 80 ms frame in isolation; the measured
error mode is context-dependent phonetics ("Quilter" -> "Keuler"). One
bidirectional attention block + FFN over the pooled sequence fixes the
information structure, not just the capacity. ~40.9M params at hidden 2048.

    stage 1   python context_train.py distill --steps 20000
    stage 2   python context_train.py ce --resume adapter_ctx_distill.npz \
                  --text-teacher-weight 0.5 --steps 6000
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
from paths import CACHE, CHECKPOINTS  # noqa: E402
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
import mlx_audio_streaming as mas                       # noqa: E402  (read-only)

OUT_DIR = CHECKPOINTS
ENC_DIM, OUT_EMB, POOL = 1024, 2560, 2
GEMMA_4BIT = Path.home() / "models/gemma-4-E4B-it-4bit-mlx"


# ── the adapter ─────────────────────────────────────────────────────────────
def build_context_adapter(hidden: int = 2048, seed: int = 0, arrays=None):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_unflatten

    class ContextAdapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = nn.LayerNorm(ENC_DIM)
            self.up = nn.Linear(ENC_DIM, hidden)
            self.attn = nn.MultiHeadAttention(hidden, 8)
            self.ln_a = nn.LayerNorm(hidden)
            self.ff1 = nn.Linear(hidden, hidden * 2)
            self.ff2 = nn.Linear(hidden * 2, hidden)
            self.ln_f = nn.LayerNorm(hidden)
            self.out = nn.Linear(hidden, OUT_EMB)

        def __call__(self, values):
            h = nn.gelu(self.up(self.ln(values)))
            usable = (h.shape[0] // POOL) * POOL
            if usable == 0:
                h = mx.mean(h, axis=0, keepdims=True)
            else:
                h = mx.mean(h[:usable].reshape(-1, POOL, hidden), axis=1)
            x = h[None, :]
            x = self.ln_a(x + self.attn(x, x, x))
            x = self.ln_f(x + self.ff2(nn.gelu(self.ff1(x))))
            return self.out(x[0])

    mx.random.seed(seed)
    adapter = ContextAdapter()
    if arrays is not None:
        flat = [(k, mx.array(v)) for k, v in arrays.items()
                if k not in ("arch", "hidden")]
        adapter.update(tree_unflatten(flat))
    mx.eval(adapter.parameters())
    return adapter


def save_ctx(path, adapter, hidden: int) -> None:
    """Persist under the architecture the module actually IS.

    Writing a streaming module out as "context_v2" would strip its perception
    heads and self-voice projection on the next load — the tag is what the
    loader dispatches on, so a wrong tag silently discards capability.
    """
    if hasattr(adapter, "head_overlap"):
        import sys as _sys
        _sys.path.insert(0, str(ROOT / "core"))
        from streaming_adapter import save_streaming
        save_streaming(path, adapter, hidden)
        return
    from mlx.utils import tree_flatten
    out = {k: np.array(v) for k, v in tree_flatten(adapter.parameters())}
    out["arch"] = np.frombuffer(b"context_v2", dtype=np.uint8)
    out["hidden"] = np.array([hidden], dtype=np.int64)
    np.savez(path, **out)


def load_ctx(path: Path):
    """Load a checkpoint under whichever architecture it declares.

    The streaming checkpoints carry perception heads and a self-voice
    projection that the plain context adapter has no parameters for, so
    building the wrong class fails with 'Module does not have parameter named
    head_speaker_change'. The arch tag is written into every checkpoint
    precisely so the loader never has to guess — and continuing to train a
    streaming checkpoint under the streaming class keeps the heads alive
    instead of silently dropping them.
    """
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    if "arch" not in arrays:
        raise SystemExit(f"{path} is not a context_v2 checkpoint")
    hidden = int(arrays["hidden"][0])
    tag = bytes(arrays["arch"]).decode(errors="replace")
    if tag.startswith("streaming"):
        import sys as _sys
        _sys.path.insert(0, str(ROOT / "core"))
        from streaming_adapter import build_streaming_adapter
        return build_streaming_adapter(hidden, arrays=arrays, causal=True), hidden
    return build_context_adapter(hidden, arrays=arrays), hidden


def rows_for(split: str, max_seconds: float, need_audio: bool):
    rows = [json.loads(l) for l in
            (CACHE / split / "manifest.jsonl").read_text().splitlines()
            if l.strip()]
    rows = [r for r in rows if r.get("seconds", 0) <= max_seconds]
    if need_audio:
        rows = [r for r in rows if r.get("audio")]
    return rows


def guard(force: bool) -> None:
    try:
        from gpu_guard import refuse_gpu_contention
        refuse_gpu_contention(force)
    except Exception:
        pass


# ── stage 1: distil from Gemma's native tower ───────────────────────────────
def command_distill(args) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import soundfile as sf
    from gemmaomni_distill import load_teacher, teacher_embeddings  # read-only

    guard(args.force_gpu)
    rows = rows_for(args.split, args.max_seconds, need_audio=True)
    print(f"{len(rows)} clips for context distillation", flush=True)
    model, processor = load_teacher()
    adapter = (load_ctx(Path(args.resume))[0] if args.resume
               else build_context_adapter(args.hidden, args.seed))

    schedule = optim.join_schedules(
        [optim.linear_schedule(0.0, args.lr, args.warmup),
         optim.step_decay(args.lr, 1.0, 10 ** 9)], [args.warmup])
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.0)

    def loss_fn(module, feat, target):
        pred = module(mx.array(feat))
        n = min(pred.shape[0], target.shape[0])
        p, t = pred[:n], target[:n]
        d = p - t
        ad = mx.abs(d)
        sl1 = mx.mean(mx.where(ad < 1.0, 0.5 * mx.square(d), ad - 0.5))
        pn = p / (mx.linalg.norm(p, axis=-1, keepdims=True) + 1e-6)
        tn = t / (mx.linalg.norm(t, axis=-1, keepdims=True) + 1e-6)
        return sl1 + 0.1 * (1.0 - mx.mean(mx.sum(pn * tn, axis=-1)))

    lg = nn.value_and_grad(adapter, loss_fn)
    rng = np.random.default_rng(args.seed)
    losses, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        row = rows[int(rng.integers(len(rows)))]
        pcm, _ = sf.read(row["audio"], dtype="float32")
        if pcm.ndim > 1:
            pcm = pcm[:, 0]
        target = mx.stop_gradient(teacher_embeddings(model, processor, pcm))
        loss, grads = lg(adapter, np.load(row["feature"]).astype(np.float32),
                         target)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        optimizer.update(adapter, grads)
        mx.eval(adapter.parameters(), optimizer.state)
        losses.append(float(loss))
        if step % args.log_every == 0 or step == 1:
            print(f"step {step:6d}  loss {float(loss):.5f}  "
                  f"recent {np.mean(losses[-args.log_every:]):.5f}  "
                  f"{(time.time() - t0) / step:.2f}s/step", flush=True)
        if args.checkpoint_every and step % args.checkpoint_every == 0:
            save_ctx(OUT_DIR / f"{Path(args.save).stem}.step{step:06d}.npz",
                     adapter, args.hidden)
    save_ctx(OUT_DIR / args.save, adapter, args.hidden)
    print(f"saved {OUT_DIR / args.save}", flush=True)


# ── stage 2: CE + optional text-equivalence KL ──────────────────────────────
def command_ce(args) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx_lm import load

    guard(args.force_gpu)
    rows = [r for r in rows_for(args.split, args.max_seconds, need_audio=False)
            if r.get("text") and r.get("bucket", "train") == "train"]
    print(f"{len(rows)} labelled training rows", flush=True)
    backbone, tokenizer = load(str(GEMMA_4BIT), lazy=False)
    backbone.freeze()
    # PROMPT VARIETY.
    # Training used to render an EMPTY instruction — the audio marker alone —
    # while every evaluation prepends a real one. Four thousand steps of that
    # teaches "audio in, transcript out, unconditionally", and the model stops
    # reading the instruction at all. It showed up as a spoken-QA case where
    # the model, asked "Who wrote Romeo and Juliet?", replied "who wrote romeo
    # and juliet" — a flawless transcript of a question it was told to answer.
    #
    # Sampling among several phrasings (including the empty one, which the
    # uninstructed evaluation still uses) makes the instruction a variable the
    # model must attend to rather than a constant it can ignore.
    INSTRUCTIONS = [
        "",
        "Transcribe the audio exactly. Reply with the transcript only.",
        "Write down exactly what was said.",
        "Transcribe this recording word for word.",
    ]

    def render(instruction: str):
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": mas.AUDIO_MARKER + instruction}],
            tokenize=False, add_generation_prompt=True)
        pre, suf = rendered.split(mas.AUDIO_MARKER, 1)
        return (tokenizer.encode(pre, add_special_tokens=False),
                tokenizer.encode(suf, add_special_tokens=False))

    PROMPTS = [render(i) for i in INSTRUCTIONS]
    prefix_ids, suffix_ids = PROMPTS[0]          # default: the empty prompt
    closing_ids = tokenizer.encode("<turn|>\n", add_special_tokens=False)
    sqrt_h = math.sqrt(OUT_EMB)

    adapter, hidden = load_ctx(Path(args.resume))

    class Alignment(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.adapter = adapter
            self.backbone.freeze()

        def logits_span(self, ids, emb, first, count):
            lm = self.backbone.language_model
            hid = lm.model(ids, input_embeddings=emb)[:, first - 1:
                                                      first - 1 + count]
            logits = (lm.model.embed_tokens.as_linear(hid)
                      if lm.tie_word_embeddings else lm.lm_head(hid))
            cap = getattr(lm, "final_logit_softcapping", None)
            return mx.tanh(logits / cap) * cap if cap else logits

    align = Alignment()
    schedule = optim.join_schedules(
        [optim.linear_schedule(0.0, args.lr, args.warmup),
         optim.step_decay(args.lr, 1.0, 10 ** 9)], [args.warmup])
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.01)

    def loss_fn(module, row):
        feat = np.load(row["feature"]).astype(np.float32)
        text_ids = tokenizer.encode(row["text"], add_special_tokens=False)[:160]
        target_ids = text_ids + closing_ids
        audio = module.adapter(mx.array(feat)) / sqrt_h
        n_audio = audio.shape[0]
        ids = mx.array(prefix_ids + [0] * n_audio + suffix_ids + target_ids,
                       dtype=mx.int32)[None, :]
        emb = module.backbone.language_model.model.embed_tokens(ids)
        start = len(prefix_ids)
        emb = mx.concatenate([emb[:, :start], audio[None, :],
                              emb[:, start + n_audio:]], axis=1)
        first = start + n_audio + len(suffix_ids)
        logits = module.logits_span(ids, emb, first, len(target_ids))
        targets = mx.array(target_ids, dtype=mx.int32)[None, :]
        loss = nn.losses.cross_entropy(logits, targets, reduction="mean")
        if args.text_teacher_weight > 0:
            t_ids = mx.array(prefix_ids + text_ids + suffix_ids + target_ids,
                             dtype=mx.int32)[None, :]
            t_first = len(prefix_ids) + len(text_ids) + len(suffix_ids)
            t_logits = mx.stop_gradient(module.logits_span(
                t_ids, module.backbone.language_model.model.embed_tokens(t_ids),
                t_first, len(target_ids)))
            lp = t_logits - mx.logsumexp(t_logits, axis=-1, keepdims=True)
            lq = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            loss = loss + args.text_teacher_weight * mx.mean(
                mx.sum(mx.exp(lp) * (lp - lq), axis=-1))
        return loss

    lg = nn.value_and_grad(align, loss_fn)
    rng = np.random.default_rng(args.seed)
    losses, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        if args.prompt_variety:
            prefix_ids, suffix_ids = PROMPTS[
                int(rng.integers(len(PROMPTS)))]
        row = rows[int(rng.integers(len(rows)))]
        loss, grads = lg(align, row)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        optimizer.update(align, grads)
        mx.eval(align.parameters(), optimizer.state)
        losses.append(float(loss))
        if step % args.log_every == 0 or step == 1:
            print(f"step {step:6d}  loss {float(loss):.4f}  "
                  f"recent {np.mean(losses[-args.log_every:]):.4f}  "
                  f"{(time.time() - t0) / step:.2f}s/step", flush=True)
        if args.checkpoint_every and step % args.checkpoint_every == 0:
            save_ctx(OUT_DIR / f"{Path(args.save).stem}.step{step:06d}.npz",
                     align.adapter, hidden)
    save_ctx(OUT_DIR / args.save, align.adapter, hidden)
    print(f"saved {OUT_DIR / args.save}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("distill", "ce"):
        sp = sub.add_parser(name)
        sp.add_argument("--split", default="train100")
        sp.add_argument("--steps", type=int, default=6000)
        sp.add_argument("--hidden", type=int, default=2048)
        sp.add_argument("--lr", type=float,
                        default=1e-4 if name == "distill" else 2e-5)
        sp.add_argument("--warmup", type=int, default=200)
        sp.add_argument("--max-seconds", type=float, default=12.0)
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--resume", default=None)
        sp.add_argument("--save",
                        default=f"adapter_ctx_{name}.npz")
        sp.add_argument("--log-every", type=int, default=200)
        sp.add_argument("--checkpoint-every", type=int, default=1000)
        sp.add_argument("--prompt-variety", action="store_true",
                        help="sample the task instruction each step so the "
                             "model conditions on it instead of ignoring it")
        sp.add_argument("--force-gpu", action="store_true")
        if name == "ce":
            sp.add_argument("--text-teacher-weight", type=float, default=0.5)
    args = ap.parse_args()
    if args.cmd == "distill":
        command_distill(args)
    else:
        command_ce(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
