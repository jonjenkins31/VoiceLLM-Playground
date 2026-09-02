#!/usr/bin/env python3
"""Distil Gemma's OWN audio tower into our owned stock-Whisper adapter.

Why this exists: training the adapter on Gemma cross-entropy from a random
start collapses. We measured 131% WER with frames piling onto one junk token;
a parallel effort measured 117% on the same objective. It is a property of the
objective — the language prior can carry the loss if the audio says nothing.

Distillation replaces that ill-posed search with a well-posed regression:

    teacher   audio -> Gemma audio_tower -> embed_audio -> (T, 2560)
    student   audio -> stock Whisper enc -> our adapter  -> (T, 2560)
    loss      MSE (+ cosine) between them

The teacher is **Gemma's own tower** — Google's weights, already aligned to
Gemma's embedding space by construction. That keeps the GemmaOmni intact:
no MiniCPM encoder, no MiniCPM projector, no Qwen ridge map, no Qwen template.
(The other effort distilled from a MiniCPM-tuned path, which works but inherits
MiniCPM's representation geometry.)

What this buys strategically: the native tower is sealed — you cannot add a
speaker, emotion or turn-end head to it. Once our adapter reproduces its
output, we own an equivalent seam that IS extensible, which is the entire
point of the owned track.

    python gemmaomni_distill.py --probe-rate          # measure teacher framerate
    python gemmaomni_distill.py --steps 2000 --save adapter_distill_v1.npz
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
from gpu_guard import (  # noqa: F401,E402
    OTHER_REPO_JOBS, refuse_gpu_contention)
from paths import CACHE, CHECKPOINTS  # noqa: E402
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT))
import mlx_audio_streaming as mas                              # noqa: E402
import gemmaomni_adapter as ca                                 # noqa: E402
from gemmaomni_adapter import OUT_DIM                           # noqa: E402

OUT_DIR = CHECKPOINTS
TRANSCRIBE = ("\n\nTranscribe the audio exactly. Reply with the transcript "
              "text only — no preamble, no corrections, no commentary.")


def load_teacher():
    """Gemma's native multimodal export — the tower plus its audio projector."""
    from native_runtime import GemmaOmniConfig
    from mlx_vlm.utils import load as vlm_load

    cfg = GemmaOmniConfig()
    model, processor = vlm_load(str(cfg.model_path), lazy=False)
    if getattr(model, "audio_tower", None) is None:
        raise SystemExit(
            f"{cfg.model_path} has no audio_tower — that export is text-only")
    return model, processor


def teacher_embeddings(model, processor, pcm: np.ndarray):
    """(T, 2560) Gemma-space audio embeddings for one clip."""
    import mlx.core as mx

    fe = processor.feature_extractor if hasattr(processor, "feature_extractor") \
        else processor
    feats = fe(np.asarray(pcm, dtype=np.float32),
               sampling_rate=mas.SAMPLE_RATE, return_tensors="np")
    keys = list(feats.keys())
    mel = mx.array(np.array(feats[keys[0]]))
    valid = mx.array(np.array(feats[keys[1]]))
    tower = model.audio_tower(mel, ~valid)[0]
    emb = model.embed_audio(tower)
    return emb[0] if emb.ndim == 3 else emb        # drop the batch axis


def command_probe_rate(args) -> None:
    """Measure the teacher's frame rate and compare with the student's.

    The student pools by gemmaomni_adapter.POOL after a 50 Hz Whisper encoder.
    Distillation needs matching sequence lengths, so this reports the POOL that
    lines them up instead of guessing from convolution arithmetic.
    """
    import soundfile as sf

    rows = [json.loads(l) for l in
            (CACHE / args.split / "manifest.jsonl").read_text().splitlines()
            if l.strip()]
    rows = [r for r in rows if r.get("audio")][:3]
    if not rows:
        raise SystemExit("need rows with audio — precompute with --save-audio")
    model, processor = load_teacher()
    front = ca.StockWhisperFrontEnd()
    for row in rows:
        pcm, _ = sf.read(row["audio"], dtype="float32")
        if pcm.ndim > 1:
            pcm = pcm[:, 0]
        t = teacher_embeddings(model, processor, pcm)
        enc = front(pcm)                       # (T50, 1024) at 50 Hz
        secs = row["seconds"]
        t_rate = t.shape[0] / secs
        print(f"  {secs:5.2f}s  teacher {tuple(t.shape)} ({t_rate:.1f} Hz)  "
              f"student-encoder {enc.shape} (50 Hz)  "
              f"-> POOL {enc.shape[0] / max(1, t.shape[0]):.2f}")
    print("\nSet gemmaomni_adapter.POOL to the ratio above (round to an int) "
          "so student and teacher sequence lengths match.")


_sampler: dict = {}          # lazily-loaded runtime model, reused across probes


def probe_and_sample(model, processor, adapter, rows, step, raw_scale=False,
                     sample=False):
    """Two quality readings per probe, from the SAME model we distil from —
    no extra weights loaded.

      geometry   content recall@10 + frame diversity, straight against Gemma's
                 vocabulary. Diversity is the collapse gate; recall is only a
                 diagnostic (it is anti-correlated with WER).
      transcript what Gemma actually says when handed the student's audio —
                 the human-readable quality reference the numbers cannot give.

    raw_scale=False (the default) divides by sqrt(2560) before splicing, which
    the model then cancels internally — the convention the trained forward
    path uses. Measured: raw scale overshoots ~50x and the model emits pure
    prior text ("Bengali script", stock pangrams), which is exactly how the
    convention was settled.
    """
    import mlx.core as mx
    import soundfile as sf

    lm = model.language_model
    embed = lm.model.embed_tokens
    tok = getattr(processor, "tokenizer", processor)

    # -- geometry ---------------------------------------------------------
    hits = total = 0
    div = []
    for row in [r for r in rows[:8] if r.get("text")][:4] or rows[:1]:
        feat = np.load(row["feature"]).astype(np.float32)
        audio = adapter(mx.array(feat))
        scores = embed.as_linear(audio if raw_scale
                                 else audio / math.sqrt(OUT_DIM))
        top = np.array(mx.argpartition(-scores, 10, axis=-1)[:, :10])
        want = set(tok.encode(row["text"], add_special_tokens=False))
        hits += len(want & {int(t) for f in top for t in f})
        total += len(want)
        div.append(len({int(f[0]) for f in top}) / max(1, len(top)))
    # -- fidelity to the teacher, plus a collapse check that needs no LLM --
    cos_l, cross = [], []
    for row in rows[:4]:
        pcm, _ = sf.read(row["audio"], dtype="float32")
        if pcm.ndim > 1:
            pcm = pcm[:, 0]
        tgt = teacher_embeddings(model, processor, pcm)
        pred = adapter(mx.array(np.load(row["feature"]).astype(np.float32)))
        n = min(pred.shape[0], tgt.shape[0])
        a = pred[:n] / (mx.linalg.norm(pred[:n], axis=-1, keepdims=True) + 1e-6)
        b = tgt[:n] / (mx.linalg.norm(tgt[:n], axis=-1, keepdims=True) + 1e-6)
        cos_l.append(float(mx.mean(mx.sum(a * b, axis=-1))))
        cross.append(np.array(mx.mean(pred, axis=0)))
    C = np.stack(cross)
    C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
    sim = C @ C.T                      # similarity MATRIX, then its upper tri
    xclip = float(sim[np.triu_indices(len(C), 1)].mean()) if len(C) > 1 else 0.0
    flag = ("COLLAPSED" if xclip > 0.995 else
            "suspect" if xclip > 0.98 else "healthy")
    print(f"    probe@{step}: cos(teacher) {np.mean(cos_l):.4f}  "
          f"recall@10 {100.0 * hits / max(1, total):5.2f}%  "
          f"diversity {100 * float(np.mean(div)):5.1f}%  "
          f"cross-clip {xclip:.4f} {flag}", flush=True)

    # -- transcript -------------------------------------------------------
    # Sample through the REAL runtime (mlx_lm text model), not the teacher's
    # language_model: the multimodal wrapper needs per_layer_inputs that a
    # direct embedding splice bypasses, so it returns prior text no matter
    # what the audio says. Measured: identical garbage at both scales through
    # that path, while the runtime path produced audio-tracking text.
    if not sample:
        return
    row = next((r for r in rows if r.get("text")), rows[0])
    try:
        sampler = _sampler.get("t")
        if sampler is None:
            sampler = ca.CleanroomTranscriber(None)
            sampler.prepare_worker()
            rendered = sampler.tokenizer.apply_chat_template(
                [{"role": "user", "content": mas.AUDIO_MARKER + TRANSCRIBE}],
                tokenize=False, add_generation_prompt=True)
            prefix, suffix = rendered.split(mas.AUDIO_MARKER, 1)
            sampler.prefix_ids = sampler.tokenizer.encode(
                prefix, add_special_tokens=False)
            sampler.suffix_ids = sampler.tokenizer.encode(
                suffix, add_special_tokens=False)
            _sampler["t"] = sampler
        sampler.adapter = adapter                 # live weights, same object
        pcm, _ = sf.read(row["audio"], dtype="float32")
        if pcm.ndim > 1:
            pcm = pcm[:, 0]
        text, _timing = sampler.transcribe(pcm)
        print(f"    sample@{step}: {text.strip()[:100]!r}", flush=True)
        print(f"    reference   : {row['text'][:100]!r}", flush=True)
    except Exception as exc:
        print(f"    sample@{step}: skipped ({type(exc).__name__}: {exc})",
              flush=True)


# ── GPU contention guard ────────────────────────────────────────────────────




def command_train(args) -> None:
    refuse_gpu_contention(getattr(args, 'force_gpu', False))
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import soundfile as sf

    rows = []
    for split in [args.split, *args.extra_split]:
        split_rows = [json.loads(line) for line in
                      (CACHE / split / "manifest.jsonl").read_text().splitlines()
                      if line.strip()]
        rows.extend(split_rows)
        print(f"  source split {split}: {len(split_rows)} rows", flush=True)
    rows = [r for r in rows if r.get("audio")]
    if args.max_seconds:
        rows = [r for r in rows if r["seconds"] <= args.max_seconds]
    if not rows:
        raise SystemExit("no audio-bearing rows; precompute with --save-audio")
    print(f"{len(rows)} clips with audio for distillation", flush=True)

    speaker_rows = {}
    for candidate in rows:
        speaker = str(candidate.get("speaker") or "").strip()
        if speaker:
            speaker_rows.setdefault(speaker, []).append(candidate)
    speaker_keys = sorted(speaker_rows)
    if args.speaker_weight:
        usable_speakers = sum(len(group) >= 2
                              for group in speaker_rows.values())
        if usable_speakers < 2:
            raise ValueError("speaker loss needs at least two labeled speakers "
                             "with repeated clips")
        print(f"  speaker preservation: {len(speaker_rows)} labeled speakers, "
              f"weight {args.speaker_weight:g}, negative margin "
              f"{args.speaker_margin:g}", flush=True)

    sample_probabilities = None
    if args.short_weight != 1.0:
        weights = np.array([
            args.short_weight if float(row["seconds"]) <= args.short_seconds
            else 1.0
            for row in rows
        ], dtype=np.float64)
        sample_probabilities = weights / weights.sum()
        short_count = sum(
            float(row["seconds"]) <= args.short_seconds for row in rows)
        short_probability = float(sample_probabilities[
            [float(row["seconds"]) <= args.short_seconds for row in rows]
        ].sum())
        print(
            f"  short replay: {short_count}/{len(rows)} clips <= "
            f"{args.short_seconds:g}s, weight {args.short_weight:g}, "
            f"expected draw share {100 * short_probability:.1f}%",
            flush=True,
        )

    model, processor = load_teacher()
    front = ca.StockWhisperFrontEnd()
    arrays = (ca.load_adapter_arrays(Path(args.resume)) if args.resume
              else ca.fresh_adapter_arrays(args.seed, args.hidden,
                                           args.architecture))
    if args.upgrade_residual:
        arrays = ca.add_residual_arrays(
            arrays, seed=args.seed, hidden=args.residual_hidden)
    if args.upgrade_residual2:
        arrays = ca.add_second_residual_arrays(
            arrays, seed=args.seed, hidden=args.residual2_hidden)
    if args.upgrade_calibration:
        arrays = ca.add_calibration_arrays(arrays)
    if args.upgrade_temporal:
        arrays = ca.add_temporal_arrays(
            arrays, seed=args.seed, hidden=args.temporal_hidden)
    if args.upgrade_temporal2:
        arrays = ca.add_second_temporal_arrays(
            arrays, seed=args.seed, hidden=args.temporal2_hidden,
            kernel=args.temporal2_kernel)
    if args.upgrade_context:
        arrays = ca.add_context_arrays(
            arrays, seed=args.seed, hidden=args.context_hidden,
            heads=args.context_heads, kernel=args.context_kernel)
    print(f"  adapter architecture: "
          f"{str(arrays.get('adapter_arch', ca.ARCH_MEAN_GELU))}", flush=True)
    adapter = ca.build_mlx_adapter(arrays)
    if args.residual_only:
        if str(arrays.get("adapter_arch")) != ca.ARCH_STACK_RESIDUAL:
            raise ValueError("--residual-only requires a residual connector")
        for module in (adapter.pre, adapter.up, adapter.mid, adapter.out):
            module.freeze()
        print("  training residual branch only; base connector frozen",
              flush=True)
    if args.residual2_only:
        if str(arrays.get("adapter_arch")) != ca.ARCH_STACK_RESIDUAL2:
            raise ValueError("--residual2-only requires a second residual")
        for module in (adapter.pre, adapter.up, adapter.mid, adapter.out,
                       adapter.res_pre, adapter.res_up, adapter.res_mid,
                       adapter.res_out):
            module.freeze()
        print("  training residual branch 2 only; prior connector frozen",
              flush=True)
    if args.calibration_only:
        if str(arrays.get("adapter_arch")) != ca.ARCH_STACK_CALIBRATION:
            raise ValueError("--calibration-only requires calibrated connector")
        for module in (adapter.pre, adapter.up, adapter.mid, adapter.out,
                       adapter.res_pre, adapter.res_up, adapter.res_mid,
                       adapter.res_out):
            module.freeze()
        print("  training 5,120-value output calibration only; connector frozen",
              flush=True)
    if args.temporal_only:
        if str(arrays.get("adapter_arch")) != ca.ARCH_STACK_TEMPORAL:
            raise ValueError("--temporal-only requires temporal connector")
        for module in (adapter.pre, adapter.up, adapter.mid, adapter.out,
                       adapter.res_pre, adapter.res_up, adapter.res_mid,
                       adapter.res_out):
            module.freeze()
        print("  training temporal residual only; prior connector frozen",
              flush=True)
    if args.temporal2_only:
        if str(arrays.get("adapter_arch")) != ca.ARCH_STACK_TEMPORAL2:
            raise ValueError("--temporal2-only requires second temporal connector")
        for module in (adapter.pre, adapter.up, adapter.mid, adapter.out,
                       adapter.res_pre, adapter.res_up, adapter.res_mid,
                       adapter.res_out, adapter.temp_pre, adapter.temp_up,
                       adapter.temp_conv, adapter.temp_mid, adapter.temp_out):
            module.freeze()
        print("  training long-context temporal residual only; all prior "
              "connector branches frozen", flush=True)
    if args.context_only:
        if str(arrays.get("adapter_arch")) != ca.ARCH_STACK_CONTEXT:
            raise ValueError("--context-only requires contextual connector")
        for module in (adapter.pre, adapter.up, adapter.mid, adapter.out,
                       adapter.res_pre, adapter.res_up, adapter.res_mid,
                       adapter.res_out, adapter.temp_pre, adapter.temp_up,
                       adapter.temp_conv, adapter.temp_mid, adapter.temp_out,
                       adapter.temp2_pre, adapter.temp2_up, adapter.temp2_conv,
                       adapter.temp2_mid, adapter.temp2_out):
            module.freeze()
        print("  training 50M contextual residual only; all proven branches "
              "frozen", flush=True)

    # Constant LR, weight decay 0.0 — the configuration that produced the
    # best Qwen-free stock-Whisper result elsewhere (16.34% WER at step 5500).
    # Decay is omitted deliberately: the useful checkpoint was non-monotonic
    # and found by sweeping, not by annealing to the end.
    schedule = optim.join_schedules(
        [optim.linear_schedule(0.0, args.lr, max(1, args.warmup)),
         optim.step_decay(args.lr, 1.0, 10 ** 9)], [max(1, args.warmup)])
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.0)

    def loss_fn(module, enc_feat, target, peer_feat, speaker_relation):
        if args.speaker_weight:
            pred, context = module(mx.array(enc_feat), return_context=True)
        else:
            pred = module(mx.array(enc_feat))
        n = min(pred.shape[0], target.shape[0])
        if n == 0:
            return mx.array(0.0)
        pred, tgt = pred[:n], target[:n]
        # smooth-L1 (Huber), not MSE: MSE lets dimensions with large
        # activations dominate the gradient. This is the loss shape that took
        # a parallel effort from 117% to 16.34% WER in one change.
        diff = pred - tgt
        absd = mx.abs(diff)
        smooth_l1 = mx.mean(mx.where(absd < 1.0, 0.5 * mx.square(diff),
                                     absd - 0.5))
        pn = pred / (mx.linalg.norm(pred, axis=-1, keepdims=True) + 1e-6)
        tn = tgt / (mx.linalg.norm(tgt, axis=-1, keepdims=True) + 1e-6)
        cos = 1.0 - mx.mean(mx.sum(pn * tn, axis=-1))
        loss = smooth_l1 + args.cosine_weight * cos
        if args.delta_weight > 0 and n > 1:
            # Match local acoustic motion as well as absolute frames. The
            # selected stack connector reaches good frame cosine while its
            # first-difference cosine remains much lower; this term preserves
            # phoneme transitions without introducing text/model outputs.
            dp = pred[1:] - pred[:-1]
            dt = tgt[1:] - tgt[:-1]
            delta_abs = mx.abs(dp - dt)
            delta_huber = mx.mean(mx.where(
                delta_abs < 1.0, 0.5 * mx.square(dp - dt),
                delta_abs - 0.5))
            dpn = dp / (mx.linalg.norm(dp, axis=-1, keepdims=True) + 1e-6)
            dtn = dt / (mx.linalg.norm(dt, axis=-1, keepdims=True) + 1e-6)
            delta_cos = 1.0 - mx.mean(mx.sum(dpn * dtn, axis=-1))
            loss = loss + args.delta_weight * (
                delta_huber + args.cosine_weight * delta_cos)
        if args.speaker_weight and speaker_relation:
            _, peer_context = module(
                mx.array(peer_feat), return_context=True)
            summary = mx.mean(context, axis=0)
            peer_summary = mx.mean(peer_context, axis=0)
            similarity = mx.sum(summary * peer_summary) / (
                (mx.linalg.norm(summary) + 1e-6) *
                (mx.linalg.norm(peer_summary) + 1e-6))
            if speaker_relation > 0:
                speaker_loss = 1.0 - similarity
            else:
                speaker_loss = mx.square(mx.maximum(
                    similarity - args.speaker_margin, 0.0))
            loss = loss + args.speaker_weight * speaker_loss
        return loss

    loss_and_grad = nn.value_and_grad(adapter, loss_fn)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    losses, started = [], time.time()
    mismatch_warned = False

    for step in range(1, args.steps + 1):
        row = rows[int(rng.choice(len(rows), p=sample_probabilities))]
        pcm, _ = sf.read(row["audio"], dtype="float32")
        if pcm.ndim > 1:
            pcm = pcm[:, 0]
        target = mx.stop_gradient(teacher_embeddings(model, processor, pcm))
        enc_feat = np.load(row["feature"]).astype(np.float32)
        peer_feat = enc_feat
        speaker_relation = 0
        speaker = str(row.get("speaker") or "").strip()
        if args.speaker_weight and speaker and len(speaker_rows[speaker]) >= 2:
            if rng.random() < 0.5:
                group = speaker_rows[speaker]
                peer = group[int(rng.integers(len(group)))]
                while peer["id"] == row["id"]:
                    peer = group[int(rng.integers(len(group)))]
                speaker_relation = 1
            else:
                other = speaker_keys[int(rng.integers(len(speaker_keys)))]
                while other == speaker:
                    other = speaker_keys[int(rng.integers(len(speaker_keys)))]
                group = speaker_rows[other]
                peer = group[int(rng.integers(len(group)))]
                speaker_relation = -1
            peer_feat = np.load(peer["feature"]).astype(np.float32)
        pred_len = max(1, enc_feat.shape[0] // ca.POOL)
        if abs(pred_len - target.shape[0]) > 2 and not mismatch_warned:
            print(f"  NOTE: student {pred_len} vs teacher {target.shape[0]} "
                  f"frames — run --probe-rate and set POOL to match; "
                  f"training on the overlap only", flush=True)
            mismatch_warned = True
        loss, grads = loss_and_grad(
            adapter, enc_feat, target, peer_feat, speaker_relation)
        grads, _ = optim.clip_grad_norm(grads, args.clip)
        optimizer.update(adapter, grads)
        mx.eval(adapter.parameters(), optimizer.state)
        losses.append(float(loss))
        if step % args.log_every == 0 or step == 1:
            print(f"step {step:5d}  loss {float(loss):8.5f}  "
                  f"recent {np.mean(losses[-args.log_every:]):8.5f}  "
                  f"{(time.time() - started) / step:5.2f}s/step", flush=True)
        if args.probe_every and step % args.probe_every == 0:
            try:
                sample = (args.sample_every > 0 and
                          step % args.sample_every == 0)
                probe_and_sample(model, processor, adapter, rows, step,
                                 sample=sample)
            except Exception as exc:
                print(f"    probe skipped: {type(exc).__name__}: {exc}",
                      flush=True)
        if args.checkpoint_every and step % args.checkpoint_every == 0:
            ca.save_any_adapter(
                OUT_DIR / f"{Path(args.save).stem}.step{step:06d}.npz",
                adapter, arch)
    ca.save_any_adapter(OUT_DIR / args.save, adapter, arch)
    print(f"saved {OUT_DIR / args.save}  "
          f"first-10 {np.mean(losses[:10]):.5f} -> "
          f"last-10 {np.mean(losses[-10:]):.5f}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--probe-rate", action="store_true")
    ap.add_argument("--split", default="devclean")
    ap.add_argument("--extra-split", action="append", default=[],
                    help="additional cached split to interleave in-memory; "
                         "repeat for multi-domain replay")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--cosine-weight", type=float, default=0.1)
    ap.add_argument("--delta-weight", type=float, default=0.0,
                    help="optional first-difference native-vector loss")
    ap.add_argument("--speaker-weight", type=float, default=0.0,
                    help="auxiliary same/different-speaker contrastive weight; "
                         "only labeled rows participate")
    ap.add_argument("--speaker-margin", type=float, default=0.3,
                    help="maximum desired cosine for different speakers")
    ap.add_argument("--max-seconds", type=float, default=12.0)
    ap.add_argument("--short-seconds", type=float, default=3.0,
                    help="duration boundary for optional short-clip replay")
    ap.add_argument("--short-weight", type=float, default=1.0,
                    help="sampling weight for clips at or below "
                         "--short-seconds; 1 keeps uniform replay")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=None,
                    help="adapter hidden width; 4096 doubles capacity")
    ap.add_argument("--arch", choices=("mlp", "context"), default="mlp",
                    help="context = 41M attention adapter (frame context)")
    ap.add_argument("--architecture", default=ca.ARCH_MEAN_GELU,
                    choices=(ca.ARCH_MEAN_GELU, ca.ARCH_STACK_SWIGLU,
                             ca.ARCH_STACK_RESIDUAL,
                             ca.ARCH_STACK_RESIDUAL2,
                             ca.ARCH_STACK_CALIBRATION,
                             ca.ARCH_STACK_TEMPORAL,
                             ca.ARCH_STACK_TEMPORAL2,
                             ca.ARCH_STACK_CONTEXT),
                    help="fresh-checkpoint connector; resume auto-detects")
    ap.add_argument("--upgrade-residual", action="store_true",
                    help="upgrade a resumed stack checkpoint with a zero-init "
                         "residual block")
    ap.add_argument("--residual-hidden", type=int, default=1024)
    ap.add_argument("--residual-only", action="store_true",
                    help="freeze the proven base and train only the residual")
    ap.add_argument("--upgrade-residual2", action="store_true",
                    help="add a zero-init second residual to a resumed first")
    ap.add_argument("--residual2-hidden", type=int, default=1024)
    ap.add_argument("--residual2-only", action="store_true",
                    help="freeze base + residual 1; train residual 2 only")
    ap.add_argument("--upgrade-calibration", action="store_true",
                    help="add exact-identity per-dimension output affine")
    ap.add_argument("--calibration-only", action="store_true",
                    help="freeze connector and train only output scale/bias")
    ap.add_argument("--upgrade-temporal", action="store_true",
                    help="add exact-zero local temporal residual")
    ap.add_argument("--temporal-hidden", type=int, default=256)
    ap.add_argument("--temporal-only", action="store_true",
                    help="freeze connector and train temporal residual only")
    ap.add_argument("--upgrade-temporal2", action="store_true",
                    help="add exact-zero long-context temporal residual")
    ap.add_argument("--temporal2-hidden", type=int, default=256)
    ap.add_argument("--temporal2-kernel", type=int, default=31)
    ap.add_argument("--temporal2-only", action="store_true",
                    help="freeze all prior branches and train temporal 2 only")
    ap.add_argument("--upgrade-context", action="store_true",
                    help="add an exact-zero attention+conv context residual")
    ap.add_argument("--context-hidden", type=int, default=1536)
    ap.add_argument("--context-heads", type=int, default=12)
    ap.add_argument("--context-kernel", type=int, default=31)
    ap.add_argument("--context-only", action="store_true",
                    help="freeze all proven branches and train context only")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--save", default="adapter_distill_v1.npz")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--checkpoint-every", type=int, default=500)
    ap.add_argument("--probe-every", type=int, default=1000,
                    help="lightweight geometry probe interval")
    ap.add_argument("--sample-every", type=int, default=0,
                    help="decoded transcript interval; loads a second Gemma "
                         "runtime, so leave disabled during memory-heavy runs")
    ap.add_argument("--force-gpu", action="store_true",
                    help="run even if the parallel effort holds the GPU")
    args = ap.parse_args()
    if args.probe_rate:
        command_probe_rate(args)
    else:
        command_train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
