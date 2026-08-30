#!/usr/bin/env python3
"""Trainer for the GEMMAOMNI adapter: stock whisper -> fresh MLP -> frozen Gemma.

GemmaOmni rules: no MiniCPM weights, no Qwen-derived anchors or teachers, no
transcript handoff at inference. Transcript labels supervise the adapter during
the curriculum stage only (next-token CE through frozen Gemma).

    python gemmaomni_train.py precompute --split validation --limit 16
    python gemmaomni_train.py train --steps 40 --save adapter_cleanroom.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
from paths import CACHE, CHECKPOINTS  # noqa: E402
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT))
import mlx_audio_streaming as mas                      # noqa: E402
from gemmaomni_adapter import (                        # noqa: E402
    ENC_DIM, OUT_DIM, STOCK_WHISPER, StockWhisperFrontEnd,
    adapter_arrays_from_module,
    build_mlx_adapter, fresh_adapter_arrays, load_adapter_arrays)

OUT_DIR = CHECKPOINTS


def _read_audio(audio: dict) -> tuple[np.ndarray, int]:
    import io
    import soundfile as sf
    pcm, rate = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
    if pcm.ndim > 1:
        pcm = pcm[:, 0]
    return pcm, rate


def _local_librispeech(root: Path):
    """Walk an extracted LibriSpeech tree. Yields (id, wav_path, text, speaker).

    Local corpora exist because HF streaming rate-limited us mid-campaign and
    nothing was cached (16 KB of metadata for a 46-hour training plan). Pull
    once from https://www.openslr.org/resources/12/ and precompute offline.
    """
    for trans in sorted(root.rglob("*.trans.txt")):
        for line in trans.read_text().splitlines():
            if not line.strip():
                continue
            item_id, _, text = line.partition(" ")
            audio = trans.parent / f"{item_id}.flac"
            if audio.exists():
                yield item_id, audio, text.strip(), item_id.split("-")[0]


_MARKERS = re.compile(r"[<\[\(](?:unk|noise|laughter|applause|silence|music|"
                      r"vocalized-noise|breath|cough|sil)[>\]\)]", re.I)
_WS = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase, strip non-speech markers, collapse whitespace.

    Applied to EVERY corpus. Raw LibriSpeech is UPPERCASE without punctuation;
    mixing it unnormalised with natural-case corpora "teaches the model their
    disagreement rather than the speech". Punctuation restoration is a separate
    task with its own data.
    """
    return _WS.sub(" ", _MARKERS.sub(" ", text or "")).strip().lower()


def split_bucket(item_id: str, val_percent: int = 10) -> str:
    """Deterministic train/validation assignment from the id's hash.

    Stable across re-runs and across separately-built caches, which is what
    makes cross-cache joins and resumed precomputes safe. Random splits give a
    different answer every time the cache is rebuilt.
    """
    bucket = int(hashlib.sha1(item_id.encode()).hexdigest()[:8], 16) % 100
    return "validation" if bucket < val_percent else "train"


def _any_audio(root: Path):
    """Walk ANY audio directory — no transcripts required.

    Distillation regresses onto the teacher's vectors, so it never reads the
    text field. That makes untranscribed audio fully usable training data, and
    it does NOT breach the "human labels beat volume" rule: there are no labels
    here at all, pseudo or otherwise. The teacher supplies exact targets.

    This is how training data can be matched to the failure domain — room and
    conversational audio, where we measure 16.67% WER against 7.94% on clean
    read speech.
    """
    exts = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in exts:
            yield path.stem, path, "", path.parent.name


NODES_DIR = ROOT / "nodes"


def encoder_from_node(node_id: str | None) -> dict:
    """Resolve a node id to the encoder its adapter was trained against.

    Passing --node is how the encoder gets swapped. Without it the historical
    whisper-medium defaults apply, so every existing command keeps working.
    Features encoded under different nodes MUST NOT share a cache split: the
    width differs, and mixing them would silently corrupt training.
    """
    if not node_id:
        return {}
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "core"))
    _sys.path.insert(0, str(ROOT))
    from node_registry import discover
    return discover(NODES_DIR)[node_id].encoder_spec()


def command_precompute_local(args) -> None:
    """Feature cache from a local corpus — no network, and runnable on CPU so
    the cache can be built while the GPU is busy elsewhere."""
    import soundfile as sf

    root = Path(args.local).expanduser()
    if not root.exists():
        raise SystemExit(f"no such corpus directory: {root}")
    out = CACHE / args.split
    feats = out / "features"
    feats.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.jsonl"
    done = set()
    if manifest.exists():
        done = {json.loads(l)["id"]
                for l in manifest.read_text().splitlines() if l.strip()}

    walker = _any_audio if args.no_transcript else _local_librispeech
    _enc = encoder_from_node(getattr(args, 'node', None))
    front = StockWhisperFrontEnd(
        device=args.device,
        source=_enc.get('source', STOCK_WHISPER),
        output_dim=int(_enc.get('output_dim', ENC_DIM)))
    augmenter = None
    if getattr(args, "augment", False):
        from augment import Augmenter
        lo, hi = (float(x) for x in args.augment_snr.split(","))
        augmenter = Augmenter(snr_range=(lo, hi), seed=args.seed_aug)
        if not augmenter.available:
            raise SystemExit("--augment needs OpenSLR-28 RIRs and/or MUSAN; "
                             "run: python augment.py --report")
        print(f"augmenting: {len(augmenter.rirs)} RIRs, "
              f"{len(augmenter.noises)} noise files, SNR {lo}-{hi} dB",
              flush=True)
    written = skipped = 0
    started = time.time()
    with manifest.open("a", buffering=1) as fh:
        for item_id, audio_path, text, speaker in walker(root):
            if written >= args.limit:
                break
            if item_id in done:
                continue
            pcm, rate = sf.read(str(audio_path), dtype="float32")
            if pcm.ndim > 1:
                pcm = pcm[:, 0]
            if rate != mas.SAMPLE_RATE:
                idx = np.linspace(0, len(pcm) - 1,
                                  int(len(pcm) * mas.SAMPLE_RATE / rate))
                pcm = pcm[idx.astype(int)].astype(np.float32)
            seconds = pcm.size / mas.SAMPLE_RATE
            ceiling = args.max_seconds or 28.0
            if not (args.min_seconds <= seconds <= ceiling):
                skipped += 1
                continue
            applied = None
            if augmenter is not None:
                pcm, applied = augmenter(pcm)
            features = front(pcm)
            path = feats / f"{item_id}.npy"
            np.save(path, features.astype(np.float16))
            entry = {"id": item_id, "feature": str(path),
                     "text": normalize_text(text),
                     "text_raw": text,
                     "bucket": split_bucket(item_id),
                     "seconds": round(seconds, 2), "speaker": speaker,
                     "source": f"local:{root.name}",
                     # licence travels with the data: only CC0/CC-BY/Apache
                     # material may train a shipped adapter
                     "licence": args.licence}
            if applied:
                entry["augment"] = applied
            if args.save_audio:
                entry["audio"] = str(audio_path)      # flac reads fine later
            fh.write(json.dumps(entry) + "\n")
            written += 1
            if written % 50 == 0:
                rate_s = written / max(1e-9, time.time() - started)
                print(f"  {written}/{args.limit}  {rate_s:.2f} clips/s "
                      f"(skipped {skipped})", flush=True)
    print(f"cached {written} examples ({skipped} out of length range) -> "
          f"{manifest}", flush=True)


def command_precompute_manifest(args) -> None:
    """Cache stock-Whisper features from a provenance JSONL archive.

    The archive remains the source of truth for the train/validation partition,
    licence, and corpus identity.  Distillation does not consume its transcript
    field, but retaining human labels makes later held-out WER possible without
    pseudo-labels or a second download.
    """
    import soundfile as sf

    source_manifest = Path(args.manifest).expanduser().resolve()
    audio_root = (Path(args.audio_root).expanduser().resolve()
                  if args.audio_root else source_manifest.parent)
    if not source_manifest.exists():
        raise SystemExit(f"no such source manifest: {source_manifest}")
    source_rows = [json.loads(line) for line in
                   source_manifest.read_text().splitlines() if line.strip()]
    if args.partition:
        source_rows = [row for row in source_rows
                       if row.get("split") == args.partition]

    out = CACHE / args.split
    feats = out / "features"
    feats.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.jsonl"
    done = ({json.loads(line)["id"] for line in manifest.read_text().splitlines()
             if line.strip()} if manifest.exists() else set())
    _enc = encoder_from_node(getattr(args, 'node', None))
    front = StockWhisperFrontEnd(
        device=args.device,
        source=_enc.get('source', STOCK_WHISPER),
        output_dim=int(_enc.get('output_dim', ENC_DIM)))
    written = skipped = 0
    started = time.time()
    with manifest.open("a", buffering=1) as output:
        for row in source_rows:
            if written >= args.limit:
                break
            item_id = str(row["id"])
            if item_id in done:
                continue
            # accept either key, and an absolute path as-is: manifests come
            # from several producers and differ only in this label
            raw = row.get("audio_path") or row.get("audio")
            if not raw:
                raise KeyError(f"{item_id}: manifest row has no audio path")
            audio_path = Path(raw)
            if not audio_path.is_absolute():
                audio_path = audio_root / raw
            if not audio_path.exists():
                raise FileNotFoundError(audio_path)
            pcm, rate = sf.read(str(audio_path), dtype="float32")
            if pcm.ndim > 1:
                pcm = pcm.mean(axis=1)
            if rate != mas.SAMPLE_RATE:
                idx = np.linspace(0, len(pcm) - 1,
                                  int(len(pcm) * mas.SAMPLE_RATE / rate))
                pcm = pcm[idx.astype(int)].astype(np.float32)
            seconds = pcm.size / mas.SAMPLE_RATE
            ceiling = args.max_seconds or 28.0
            if not (args.min_seconds <= seconds <= ceiling):
                skipped += 1
                continue
            features = front(pcm)
            feature_path = feats / (hashlib.sha1(item_id.encode()).hexdigest()
                                    + ".npy")
            np.save(feature_path, features.astype(np.float16))
            entry = {
                "id": item_id, "feature": str(feature_path),
                "audio": str(audio_path),
                # accept either key: producers differ, and a missing
                # transcript here silently yields an unusable clip that only
                # shows up much later as "0 clips" in the mixer
                "text": normalize_text(str(row.get("transcript")
                                           or row.get("text") or "")),
                "text_raw": str(row.get("transcript") or row.get("text") or ""),
                "bucket": str(row.get("split") or split_bucket(item_id)),
                "seconds": round(seconds, 3), "speaker": "",
                "source": str(row.get("dataset") or row.get("source") or
                              "manifest"),
                "licence": str(row.get("license") or row.get("licence") or
                               "unknown"),
            }
            output.write(json.dumps(entry) + "\n")
            written += 1
            if written == 1 or written % 100 == 0:
                rate_s = written / max(1e-9, time.time() - started)
                print(f"  {written}/{min(args.limit, len(source_rows))}  "
                      f"{rate_s:.2f} clips/s (skipped {skipped})", flush=True)
    print(f"cached {written} manifest examples ({skipped} out of range) -> "
          f"{manifest}", flush=True)


def command_precompute(args) -> None:
    if getattr(args, "manifest", None):
        return command_precompute_manifest(args)
    if getattr(args, "local", None):
        return command_precompute_local(args)
    from datasets import Audio, load_dataset

    out = CACHE / args.split
    feats = out / "features"
    feats.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.jsonl"
    done = set()
    if manifest.exists():
        done = {json.loads(l)["id"] for l in manifest.read_text().splitlines() if l.strip()}

    print(f"streaming LibriSpeech clean/{args.split}…", flush=True)
    ds = load_dataset("openslr/librispeech_asr", "clean", split=args.split,
                      streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    front = StockWhisperFrontEnd()
    written = 0
    with manifest.open("a", buffering=1) as fh:
        for row in ds:
            if written >= args.limit:
                break
            item = str(row.get("id") or written)
            if item in done:
                continue
            pcm, rate = _read_audio(row["audio"])
            if rate != mas.SAMPLE_RATE:
                idx = np.linspace(0, len(pcm) - 1,
                                  int(len(pcm) * mas.SAMPLE_RATE / rate))
                pcm = pcm[idx.astype(int)].astype(np.float32)
            if pcm.size > mas.SAMPLE_RATE * 28 or pcm.size < mas.SAMPLE_RATE:
                continue
            features = front(pcm)
            path = feats / f"{item.replace('/', '_')}.npy"
            np.save(path, features.astype(np.float16))
            entry = {"id": item, "feature": str(path), "text": row["text"],
                     "seconds": round(pcm.size / mas.SAMPLE_RATE, 2)}
            if args.save_audio:
                import soundfile as sf
                wav_path = feats / f"{item.replace('/', '_')}.wav"
                sf.write(wav_path, pcm, mas.SAMPLE_RATE)
                entry["audio"] = str(wav_path)
            fh.write(json.dumps(entry) + "\n")
            written += 1
            if written % 25 == 0:
                print(f"  {written}/{args.limit}", flush=True)
    print(f"cached {written} examples -> {manifest}", flush=True)


def _render_parts(tokenizer):
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": mas.AUDIO_MARKER}],
        tokenize=False, add_generation_prompt=True)
    prefix, suffix = rendered.split(mas.AUDIO_MARKER, 1)
    return (tokenizer.encode(prefix, add_special_tokens=False),
            tokenizer.encode(suffix, add_special_tokens=False),
            tokenizer.encode("<turn|>\n", add_special_tokens=False))


# ── GPU contention guard ────────────────────────────────────────────────────
OTHER_REPO_JOBS = ("stock_whisper_gemma.py", "prepare_paired_audio.py",
                   "omni.py --bench", "training/run.sh", "research/sweep.sh",
                   # added after a 7GB bench.py run went undetected and would
                   # have had its timings corrupted by a concurrent start
                   "dev/benchmark/bench.py", "bench.py", "research/wer_corpus.py",
                   "jaeger_agent_omni.live", "jaeger_agent_omni.omni")


def refuse_gpu_contention(force: bool = False) -> None:
    """Refuse to start while the parallel effort holds the GPU.

    Concurrent Metal work does not just slow things down, it corrupts
    measurements: they recorded a 635 ms pipeline reading 48,514 ms. Their
    trainer already scans for OUR job names; this is the reciprocal check so
    neither side has to remember. Override with --force-gpu.
    """
    import os
    import subprocess
    try:
        ps = subprocess.run(["ps", "-Ao", "pid=,ppid=,command="],
                            capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return
    mine = {os.getpid(), os.getppid()}
    hits = set()
    for line in ps.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        pid, ppid, cmd = parts
        # Skip our own process tree: this function's source lists the job
        # names, so a heredoc or -c invocation carrying it would match itself.
        if int(pid) in mine or int(ppid) in mine:
            continue
        if "refuse_gpu_contention" in cmd or "OTHER_REPO_JOBS" in cmd:
            continue
        # Must be a real interpreter invocation. A bare substring match hit
        # the other agent's IDE process, whose command line carried these job
        # names as pasted prompt TEXT — blocking legitimate work twice.
        if not re.match(r"^(\S*python[0-9.]*|/bin/bash|bash)\s", cmd):
            continue
        for job in OTHER_REPO_JOBS:
            if job in cmd:
                hits.add(job)
    hits = sorted(hits)
    if hits and not force:
        raise SystemExit(
            f"REFUSING to start: the parallel effort appears to be running "
            f"({', '.join(hits)}). Concurrent Metal work corrupts timing and "
            f"WER measurements on this machine. Wait, or pass --force-gpu.")
    if hits:
        print(f"WARNING: running alongside {', '.join(hits)} — timings and "
              f"WER from this run are not comparable", flush=True)


def command_train(args) -> None:
    refuse_gpu_contention(getattr(args, 'force_gpu', False))
    import math
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx_lm import load

    rows = [json.loads(l) for l in
            (CACHE / args.split / "manifest.jsonl").read_text().splitlines()
            if l.strip()]
    if not rows:
        raise SystemExit("empty manifest — run precompute first")
    if args.bucket:
        rows = [r for r in rows if r.get("bucket", "train") == args.bucket]
        print(f"bucket filter {args.bucket}: {len(rows)} rows", flush=True)
    if args.max_seconds:
        kept = [r for r in rows if r.get("seconds", 0) <= args.max_seconds]
        print(f"length filter <={args.max_seconds}s: {len(kept)}/{len(rows)}",
              flush=True)
        rows = kept or rows
    print(f"{len(rows)} training examples", flush=True)

    backbone, tokenizer = load(str(mas.DEFAULT_MODEL), lazy=False)
    backbone.freeze()
    prefix_ids, suffix_ids, closing_ids = _render_parts(tokenizer)
    sqrt_hidden = math.sqrt(OUT_DIM)

    from gemmaomni_adapter import make_adapter, save_any_adapter
    _adapter, _arch = make_adapter(getattr(args, "arch", "mlp"),
                                   getattr(args, "hidden", None),
                                   args.seed, args.resume)
    print(f"adapter arch: {_arch}", flush=True)

    class Alignment(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.adapter = _adapter
            self.backbone.freeze()

        def logits_for_targets(self, ids, input_embeddings, first, count):
            lm = self.backbone.language_model
            hidden = lm.model(ids, input_embeddings=input_embeddings)
            hidden = hidden[:, first - 1:first - 1 + count]
            if lm.tie_word_embeddings:
                logits = lm.model.embed_tokens.as_linear(hidden)
            else:
                logits = lm.lm_head(hidden)
            if lm.final_logit_softcapping is not None:
                cap = lm.final_logit_softcapping
                logits = mx.tanh(logits / cap) * cap
            return logits

    alignment = Alignment()
    # Warmup then cosine decay. v1 blew its output RMS from 1.35 to 3.24 and
    # collapsed into a degenerate "ignore the audio" minimum; a flat LR from
    # step 1 on a fresh adapter is the usual cause.
    warm = max(1, args.warmup)
    schedule = optim.join_schedules(
        [optim.linear_schedule(0.0, args.lr, warm),
         optim.cosine_decay(args.lr, max(1, args.steps - warm))], [warm])
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.01)

    def loss_fn(module, row):
        cached = np.load(row["feature"]).astype(np.float32)
        text_ids = tokenizer.encode(row["text"], add_special_tokens=False)[:160]
        target_ids = text_ids + closing_ids
        # audio first: the adapter pools, so its output length is what the
        # placeholder span must match
        audio = module.adapter(mx.array(cached)) / sqrt_hidden
        n_audio = audio.shape[0]
        all_ids = prefix_ids + [0] * n_audio + suffix_ids + target_ids
        ids = mx.array(all_ids, dtype=mx.int32)[None, :]
        token_embeddings = module.backbone.language_model.model.embed_tokens(ids)
        start = len(prefix_ids)
        embeddings = mx.concatenate(
            [token_embeddings[:, :start], audio[None, :],
             token_embeddings[:, start + n_audio:]], axis=1)
        first = len(prefix_ids) + n_audio + len(suffix_ids)
        logits = module.logits_for_targets(ids, embeddings, first,
                                           len(target_ids))
        targets = mx.array(target_ids, dtype=mx.int32)[None, :]
        loss = nn.losses.cross_entropy(logits, targets, reduction="mean")
        if args.text_teacher_weight > 0:
            # Ultravox-style text-equivalence: teacher = the SAME frozen Gemma
            # reading the true transcript as text at the audio span's position.
            # KL(student || teacher) over the target span teaches the audio
            # path to make Gemma behave as if it had read the text. Ceiling =
            # transcript quality (human labels, effectively Whisper's <1%),
            # NOT an embedding teacher's WER — this is the objective that can
            # pass the 22.88% native-tower ceiling. Soft distributions also
            # carry calibrated uncertainty that hard CE labels cannot.
            t_all = prefix_ids + text_ids + suffix_ids + target_ids
            t_ids = mx.array(t_all, dtype=mx.int32)[None, :]
            t_first = len(prefix_ids) + len(text_ids) + len(suffix_ids)
            t_logits = mx.stop_gradient(module.logits_for_targets(
                t_ids,
                module.backbone.language_model.model.embed_tokens(t_ids),
                t_first, len(target_ids)))
            log_p = t_logits - mx.logsumexp(t_logits, axis=-1, keepdims=True)
            log_q = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            kl = mx.mean(mx.sum(mx.exp(log_p) * (log_p - log_q), axis=-1))
            loss = loss + args.text_teacher_weight * kl
        return loss

    loss_and_grad = nn.value_and_grad(alignment, loss_fn)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    losses = []
    baseline_recall = [None]        # first probe sets the floor comparison
    started = time.time()

    def add_grads(into, extra):
        """Accumulate gradient trees. Variable-length audio makes real batching
        awkward (every clip is a different sequence length), so average
        several single-example gradients instead — same variance reduction,
        no padding. Batch-1 gradients swung loss 1.5-4.2 between steps."""
        if into is None:
            return extra
        return {k: (add_grads(v, extra[k]) if isinstance(v, dict) else v + extra[k])
                for k, v in into.items()}

    def scale_grads(tree, factor):
        return {k: (scale_grads(v, factor) if isinstance(v, dict) else v * factor)
                for k, v in tree.items()}

    for step in range(1, args.steps + 1):
        accum = None
        step_loss = 0.0
        for _ in range(args.accumulate):
            row = rows[int(rng.integers(len(rows)))]
            loss, grads = loss_and_grad(alignment, row)
            accum = add_grads(accum, grads)
            step_loss += float(loss)
        loss = step_loss / args.accumulate
        if args.accumulate > 1:
            accum = scale_grads(accum, 1.0 / args.accumulate)
        accum, _norm = optim.clip_grad_norm(accum, args.clip)
        optimizer.update(alignment, accum)
        mx.eval(alignment.parameters(), optimizer.state)
        losses.append(float(loss))
        if step % args.log_every == 0 or step == 1:
            recent = np.mean(losses[-args.log_every:])
            print(f"step {step:5d}  loss {float(loss):7.4f}  "
                  f"recent-mean {recent:7.4f}  "
                  f"{(time.time() - started) / step:5.2f}s/step", flush=True)
        if args.probe_every and step % args.probe_every == 0:
            recall, diversity = probe_recall(
                alignment.adapter, rows[:5], tokenizer, alignment.backbone, step)
            if baseline_recall[0] is None:
                baseline_recall[0] = (recall, diversity)
            base_recall, base_div = baseline_recall[0]
            # ABORT on frame-diversity collapse only. That is the unambiguous
            # pathology: v1 fell 86% -> 45% with frames piling onto one junk
            # token. Content recall is NOT the success signal — a parallel
            # effort found a recall-preferred checkpoint still scored 106% WER,
            # i.e. soft audio prompts need not sit on vocabulary rows. So a
            # recall drop only warns.
            if recall < base_recall * args.abort_below:
                print(f"    WARN: content recall {recall:.2f}% is below "
                      f"{args.abort_below:.0%} of baseline {base_recall:.2f}% "
                      f"(diagnostic only — not necessarily failure)", flush=True)
            if diversity < base_div * args.abort_below:
                np.savez(OUT_DIR / f"{Path(args.save).stem}.collapsed.npz",
                         **adapter_arrays_from_module(alignment.adapter))
                raise SystemExit(
                    f"ABORT at step {step}: frame diversity {diversity:.1f}% "
                    f"fell below {args.abort_below:.0%} of the {base_div:.1f}% "
                    f"baseline — frames are collapsing onto a single token, "
                    f"which is the degenerate 'ignore the audio' minimum. "
                    f"Checkpoint saved as *.collapsed.npz for inspection.")
        if args.checkpoint_every and step % args.checkpoint_every == 0:
            path = OUT_DIR / f"{Path(args.save).stem}.step{step:06d}.npz"
            np.savez(path, **adapter_arrays_from_module(alignment.adapter))
            print(f"  checkpoint {path.name}", flush=True)
    final = OUT_DIR / args.save
    save_any_adapter(final, alignment.adapter, _arch)
    print(f"saved {final}  first-10 mean {np.mean(losses[:10]):.4f} -> "
          f"last-10 mean {np.mean(losses[-10:]):.4f}", flush=True)


def probe_recall(adapter, rows, tokenizer, backbone, step) -> float:
    """In-training pre-Gemma signal: are the TRUE transcript tokens showing up
    near the audio frames? Rising = learning content. Falling = collapsing."""
    import math
    import mlx.core as mx

    embed = backbone.language_model.model.embed_tokens
    hits = total = 0
    diversity = []
    for row in rows:
        feat = np.load(row["feature"]).astype(np.float32)
        audio = adapter(mx.array(feat)) / math.sqrt(OUT_DIM)
        scores = embed.as_linear(audio)
        top = np.array(mx.argpartition(-scores, 10, axis=-1)[:, :10])
        want = set(tokenizer.encode(row["text"], add_special_tokens=False))
        hits += len(want & {int(t) for frame in top for t in frame})
        total += len(want)
        diversity.append(len({int(f[0]) for f in top}) / max(1, len(top)))
    recall = 100.0 * hits / max(1, total)
    div = 100.0 * float(np.mean(diversity))
    print(f"    probe@{step}: content recall@10 {recall:5.2f}%  "
          f"frame diversity {div:5.1f}%", flush=True)
    return recall, div


def command_probe(args) -> None:
    """PRE-GEMMA check: what does the adapter's output look like in Gemma's
    own vocabulary, before any generation happens?

    Each audio frame is scored against every token embedding (the same
    `as_linear` dot product the model's output head uses). Two readouts:

      nearest-token strip   the frames decoded greedily — "what the audio
                            looks like to Gemma" — catches mode collapse
                            (every frame -> same token) instantly
      content recall@k      fraction of the TRUE transcript's tokens that
                            appear in some frame's top-k. Random ~= 0; rising
                            recall is the phase change from "learned the
                            domain" to "learned the content", and it moves
                            long before WER does.
    """
    import math
    import mlx.core as mx
    from mlx_lm import load
    from gemmaomni_adapter import (build_mlx_adapter, fresh_adapter_arrays,
                                   load_adapter_arrays)

    rows = [json.loads(l) for l in
            (CACHE / args.split / "manifest.jsonl").read_text().splitlines()
            if l.strip()][: args.limit]
    model, tokenizer = load(str(mas.DEFAULT_MODEL), lazy=False)
    embed = model.language_model.model.embed_tokens
    adapters = {}
    adapters["fresh"] = build_mlx_adapter(fresh_adapter_arrays())
    if args.adapter:
        adapters[Path(args.adapter).stem] = build_mlx_adapter(
            load_adapter_arrays(Path(args.adapter)))

    for name, adapter in adapters.items():
        hits = total = 0
        collapse = []
        for row in rows:
            feat = np.load(row["feature"]).astype(np.float32)
            # raw-embedding scale, exactly what the runtime feeds the model
            audio = adapter(mx.array(feat)) / math.sqrt(OUT_DIM)
            scores = embed.as_linear(audio)               # (frames, vocab)
            top = mx.argpartition(-scores, args.topk, axis=-1)[:, :args.topk]
            mx.eval(top)
            top_sets = np.array(top)
            frame_top1 = [int(t[0]) for t in top_sets]
            collapse.append(len(set(frame_top1)) / max(1, len(frame_top1)))
            want = set(tokenizer.encode(row["text"], add_special_tokens=False))
            found = set(int(t) for frame in top_sets for t in frame)
            hits += len(want & found)
            total += len(want)
            if args.show and row is rows[0]:
                strip = tokenizer.decode(frame_top1[:40])
                print(f"  [{name}] nearest-token strip: {strip[:160]!r}")
                print(f"  [{name}] true text          : {row['text'][:80]!r}")
        print(f"{name:<28} content recall@{args.topk} "
              f"{100.0 * hits / max(1, total):5.1f}%   "
              f"frame diversity {100 * float(np.mean(collapse)):5.1f}% "
              f"(100% = every frame a different token, low = mode collapse)")


def command_eval(args) -> None:
    from gemmaomni_adapter import CleanroomTranscriber

    rows = [json.loads(l) for l in
            (CACHE / args.split / "manifest.jsonl").read_text().splitlines()
            if l.strip()]
    rows = [r for r in rows if r.get("audio")][: args.limit]
    if not rows:
        raise SystemExit("no audio-bearing rows — precompute with --save-audio")
    adapter = Path(args.adapter) if args.adapter else None
    print(f"evaluating {len(rows)} held-out clips, adapter="
          f"{adapter or 'FRESH/untrained'}", flush=True)
    t = CleanroomTranscriber(adapter, model_path=(Path(args.model)
                                                  if args.model else None))
    t.prepare_worker()
    instruction = ("\n\nTranscribe the audio exactly. Reply with the "
                   "transcript text only — no preamble, no corrections, "
                   "no commentary.")
    rendered = t.tokenizer.apply_chat_template(
        [{"role": "user", "content": mas.AUDIO_MARKER + instruction}],
        tokenize=False, add_generation_prompt=True)
    prefix, suffix = rendered.split(mas.AUDIO_MARKER, 1)
    t.prefix_ids = t.tokenizer.encode(prefix, add_special_tokens=False)
    t.suffix_ids = t.tokenizer.encode(suffix, add_special_tokens=False)
    import soundfile as sf
    edits = words = 0
    for i, row in enumerate(rows):
        pcm, _ = sf.read(row["audio"], dtype="float32")
        text, _timing = t.transcribe(pcm)
        ref = mas._words(row["text"])
        edits += mas._word_distance(ref, mas._words(text))
        words += len(ref)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(rows)}  running WER "
                  f"{100.0 * edits / max(1, words):.2f}%", flush=True)
    print(f"held-out WER: {100.0 * edits / max(1, words):.2f}% "
          f"({edits} edits / {words} words)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pre = sub.add_parser("precompute")
    pre.add_argument("--split", default="validation")
    pre.add_argument("--limit", type=int, default=200)
    pre.add_argument("--local", default=None,
                     help="extracted LibriSpeech dir (e.g. "
                          "~/datasets/librispeech/LibriSpeech/dev-clean). "
                          "Skips HF streaming entirely.")
    pre.add_argument("--manifest", default=None,
                     help="provenance JSONL with id/audio_path/split fields")
    pre.add_argument("--audio-root", default=None,
                     help="root for manifest audio_path; defaults to the "
                          "manifest's directory")
    pre.add_argument("--partition", choices=("train", "validation"),
                     default=None, help="retain only this manifest partition")
    pre.add_argument("--device", default="mps", choices=("mps", "cpu"),
                     help="cpu keeps the GPU free for other work")
    pre.add_argument("--node", default=None,
                     help="encode with this node's encoder instead of the "
                          "whisper-medium default; features of different "
                          "widths must never share a cache split")
    pre.add_argument("--max-seconds", type=float, default=0.0,
                     help="only cache clips at or under this length — used to "
                          "build the short-clip curriculum set")
    pre.add_argument("--min-seconds", type=float, default=1.0)
    pre.add_argument("--no-transcript", action="store_true",
                     help="walk any audio directory; text stays empty. Valid "
                          "for DISTILLATION only (it never reads text).")
    pre.add_argument("--augment", action="store_true",
                     help="room impulse response + noise before the encoder")
    pre.add_argument("--augment-snr", default="5,20",
                     help="SNR range in dB, e.g. 5,20")
    pre.add_argument("--seed-aug", type=int, default=0)
    pre.add_argument("--licence", default="CC-BY-4.0",
                     help="licence of the source corpus; recorded per row so "
                          "NC/research material can never reach a shipped "
                          "adapter unnoticed")
    pre.add_argument("--save-audio", action="store_true",
                     help="also keep 16k wavs so `eval` can run end to end")
    tr = sub.add_parser("train")
    tr.add_argument("--split", default="validation")
    tr.add_argument("--steps", type=int, default=1000)
    tr.add_argument("--lr", type=float, default=1e-4)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--resume", default=None)
    tr.add_argument("--save", default="adapter_cleanroom.npz")
    tr.add_argument("--log-every", type=int, default=10)
    tr.add_argument("--warmup", type=int, default=300)
    tr.add_argument("--arch", choices=("mlp", "context"), default="mlp")
    tr.add_argument("--hidden", type=int, default=None)
    tr.add_argument("--text-teacher-weight", type=float, default=0.0,
                    help="Ultravox-style KL to Gemma-reading-the-transcript; "
                         "0.5 is the literature ballpark. Costs one extra "
                         "teacher forward per step.")
    tr.add_argument("--bucket", default=None, choices=("train", "validation"),
                    help="deterministic hash split; omit to use everything")
    tr.add_argument("--clip", type=float, default=1.0)
    tr.add_argument("--accumulate", type=int, default=1,
                    help="examples averaged per optimizer step (batch-1 "
                         "gradients are noisy; 4 is a good default)")
    tr.add_argument("--max-seconds", type=float, default=0.0,
                    help="skip clips longer than this (shorter clips = more "
                         "steps/hour early in the curriculum)")
    tr.add_argument("--checkpoint-every", type=int, default=0)
    tr.add_argument("--abort-below", type=float, default=0.75,
                    help="stop if content recall falls below this fraction of "
                         "its first measurement (collapse guard)")
    tr.add_argument("--probe-every", type=int, default=0,
                    help="run the pre-Gemma recall probe every N steps")
    ev = sub.add_parser("eval")
    ev.add_argument("--split", default="validation")
    ev.add_argument("--adapter", default=None)
    ev.add_argument("--limit", type=int, default=100)
    ev.add_argument("--model", default=None,
                    help="Gemma export to evaluate against; default is the "
                         "runtime 4-bit model. Use the full multimodal export "
                         "to match a distillation teacher.")
    pb = sub.add_parser("probe", help="pre-Gemma: nearest vocabulary tokens")
    pb.add_argument("--split", default="validation")
    pb.add_argument("--adapter", default=None)
    pb.add_argument("--limit", type=int, default=8)
    pb.add_argument("--topk", type=int, default=10)
    pb.add_argument("--show", action="store_true", default=True)
    ap.add_argument("--force-gpu", action="store_true",
                    help="run even if the parallel effort holds the GPU")
    args = ap.parse_args()
    if args.cmd == "precompute":
        command_precompute(args)
    elif args.cmd == "probe":
        command_probe(args)
    elif args.cmd == "eval":
        command_eval(args)
    else:
        command_train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
