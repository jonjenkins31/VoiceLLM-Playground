#!/usr/bin/env python3
"""Train MiniCPM-o's final audio projector against a frozen Gemma 4 E4B.

The file is intentionally self-contained.  It has three process-sized stages:

  init       write the token-space-map initialization as an adapter checkpoint
  convert    make a memory-safe 4-bit MLX copy of the local Gemma checkpoint
  precompute cache LibriSpeech at the exact input to audio_projector.linear2
  train      optimize only that 4096 -> 2560 linear layer with transcript CE

Examples:
  .venv/bin/python train_audio_adapter.py init
  .venv/bin/python train_audio_adapter.py precompute --split validation --max-examples 8
  .venv/bin/python train_audio_adapter.py train --max-steps 20

The cached feature is AvgPool5(ReLU(linear1(Whisper(audio)))).  Pooling can be
moved before linear2 exactly because linear2 is affine, so a checkpoint can be
copied directly into the native GGUF's linear2 weight and bias.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
MINICPM_AUDIO = (
    Path.home()
    / "models"
    / "MiniCPM-o-4_5-gguf"
    / "audio"
    / "MiniCPM-o-4_5-audio-F16.gguf"
)
GEMMA_HF = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--google--gemma-4-E4B-it"
    / "snapshots"
    / "ee0ef6023621cff504d758262d4e04895a5af4a2"
)
GEMMA_MLX = Path.home() / "models" / "gemma-4-E4B-it-4bit-mlx"
GEMMA_GGUF = (
    Path.home()
    / ".lmstudio/models/lmstudio-community/gemma-4-E4B-it-GGUF"
    / "gemma-4-E4B-it-Q4_K_M.gguf"
)
WORK = Path.home() / "models" / "gemma-audio-adapter"
DEFAULT_CHECKPOINT = WORK / "adapter_init.npz"
SAMPLE_RATE = 16_000
IN_DIM = 4096
OUT_DIM = 2560
POOL_STEP = 5
AUDIO_MARKER = "__MINICPM_AUDIO_EMBEDDINGS__"


def _tensor(reader, name: str) -> np.ndarray:
    from gguf.quants import dequantize

    try:
        tensor = next(t for t in reader.tensors if t.name == name)
    except StopIteration as exc:
        raise KeyError(f"missing tensor {name!r}") from exc
    return dequantize(tensor.data, tensor.tensor_type).astype(np.float32)


def initial_adapter() -> tuple[np.ndarray, np.ndarray]:
    """Return the existing W_fwd-composed linear2 in PyTorch/GGUF layout."""
    from gguf import GGUFReader

    reader = GGUFReader(str(MINICPM_AUDIO))
    old_weight = _tensor(reader, "audio_projector.linear2.weight")
    old_bias = _tensor(reader, "audio_projector.linear2.bias")
    word_map = np.load(ROOT / "W_fwd.npy").astype(np.float32)
    if word_map.shape != (IN_DIM, OUT_DIM):
        raise ValueError(f"W_fwd has unexpected shape {word_map.shape}")
    return word_map.T @ old_weight, word_map.T @ old_bias


def save_adapter(path: Path, weight, bias, **metadata) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    weight = np.asarray(weight, dtype=np.float32)
    bias = np.asarray(bias, dtype=np.float32)
    if weight.shape != (OUT_DIM, IN_DIM) or bias.shape != (OUT_DIM,):
        raise ValueError(f"bad adapter shapes: weight={weight.shape}, bias={bias.shape}")
    payload = {
        "weight": weight,
        "bias": bias,
        "format_version": np.array(1, dtype=np.int32),
        "input_boundary": np.array("avgpool5(relu(audio_projector.linear1(APM)))"),
        "native_input_scale": np.array(1.0, dtype=np.float32),
    }
    for key, value in metadata.items():
        if value is not None:
            payload[key] = np.asarray(value)
    # A checkpoint is the product of hours of Metal work.  np.savez writes the
    # archive in place, so interruption can replace the last good checkpoint
    # with a truncated zip.  Finish and fsync a sibling file before the atomic
    # rename; readers then observe either the old complete checkpoint or the
    # new complete checkpoint, never an in-between state.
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


def save_training_checkpoint(args, weight, bias, **metadata) -> None:
    """Update the resume checkpoint and optionally retain this exact step."""
    save_adapter(args.output, weight, bias, **metadata)
    if args.keep_step_checkpoints and metadata.get("step") is not None:
        step = int(metadata["step"])
        snapshot = args.output.with_name(
            f"{args.output.stem}.step{step:06d}{args.output.suffix}"
        )
        save_adapter(snapshot, weight, bias, **metadata)


def command_init(args) -> None:
    weight, bias = initial_adapter()
    save_adapter(args.output, weight, bias, initialized_from="W_fwd")
    print(f"wrote {args.output}")
    print(f"weight={weight.shape}, bias={bias.shape}, weight_rms={np.sqrt(np.mean(weight**2)):.6f}")


def command_convert(args) -> None:
    """Convert Gemma while discarding only its redundant shared-K/V tensors."""
    from mlx_lm.convert import convert
    from mlx_lm.models import gemma4_text

    original_sanitize = gemma4_text.Model.sanitize

    def sanitize_shared_kv(model, weights):
        sanitized = original_sanitize(model, weights)
        first_shared = model.args.num_hidden_layers - model.args.num_kv_shared_layers
        dropped = []
        pattern = re.compile(
            r"(?:^|\.)layers\.(\d+)\.self_attn\.(?:k_proj|v_proj|k_norm)\.weight$"
        )
        for key in list(sanitized):
            match = pattern.search(key)
            if match and int(match.group(1)) >= first_shared:
                dropped.append(key)
                del sanitized[key]
        expected = model.args.num_kv_shared_layers * 3
        if len(dropped) != expected:
            raise RuntimeError(
                f"expected {expected} redundant shared-K/V tensors, found {len(dropped)}; "
                "refusing an ambiguous conversion"
            )
        print(f"discarded {len(dropped)} redundant K/V tensors for layers {first_shared}+")
        return sanitized

    # Runtime-only compatibility shim: neither the installed package nor the
    # source checkpoint is edited.
    gemma4_text.Model.sanitize = sanitize_shared_kv
    try:
        convert(
            hf_path=str(args.hf_model),
            mlx_path=str(args.output),
            quantize=True,
            q_group_size=args.group_size,
            q_bits=args.bits,
            q_mode="affine",
        )
    finally:
        gemma4_text.Model.sanitize = original_sanitize


def _gguf_to_whisper_state(reader) -> dict[str, "object"]:
    import torch

    mapping = {
        "encoder.conv1.weight": "conv1.weight",
        "encoder.conv1.bias": "conv1.bias",
        "encoder.conv2.weight": "conv2.weight",
        "encoder.conv2.bias": "conv2.bias",
        "encoder.positional_embedding": "embed_positions.weight",
        "encoder.ln_post.weight": "layer_norm.weight",
        "encoder.ln_post.bias": "layer_norm.bias",
    }
    for layer in range(24):
        g = f"encoder.blocks.{layer}"
        h = f"layers.{layer}"
        mapping.update(
            {
                f"{g}.attn.key.weight": f"{h}.self_attn.k_proj.weight",
                f"{g}.attn.query.weight": f"{h}.self_attn.q_proj.weight",
                f"{g}.attn.query.bias": f"{h}.self_attn.q_proj.bias",
                f"{g}.attn.value.weight": f"{h}.self_attn.v_proj.weight",
                f"{g}.attn.value.bias": f"{h}.self_attn.v_proj.bias",
                f"{g}.attn.out.weight": f"{h}.self_attn.out_proj.weight",
                f"{g}.attn.out.bias": f"{h}.self_attn.out_proj.bias",
                f"{g}.attn_ln.weight": f"{h}.self_attn_layer_norm.weight",
                f"{g}.attn_ln.bias": f"{h}.self_attn_layer_norm.bias",
                f"{g}.mlp.0.weight": f"{h}.fc1.weight",
                f"{g}.mlp.0.bias": f"{h}.fc1.bias",
                f"{g}.mlp.2.weight": f"{h}.fc2.weight",
                f"{g}.mlp.2.bias": f"{h}.fc2.bias",
                f"{g}.mlp_ln.weight": f"{h}.final_layer_norm.weight",
                f"{g}.mlp_ln.bias": f"{h}.final_layer_norm.bias",
            }
        )
    state = {}
    for src, dst in mapping.items():
        value = _tensor(reader, src)
        # ggml represents Conv1d bias as a two-dimensional (channels, 1)
        # tensor; torch.nn.Conv1d uses a flat vector.
        if src in ("encoder.conv1.bias", "encoder.conv2.bias"):
            value = value.reshape(-1)
        state[dst] = torch.from_numpy(value)
    return state


class AudioFrontEnd:
    """The frozen native audio tower through the pre-linear2 cache boundary."""

    def __init__(self, device: str):
        import torch
        from gguf import GGUFReader
        from transformers import WhisperConfig, WhisperFeatureExtractor
        from transformers.models.whisper.modeling_whisper import WhisperEncoder

        self.torch = torch
        self.device = torch.device(device)
        reader = GGUFReader(str(MINICPM_AUDIO))
        config = WhisperConfig(
            d_model=1024,
            encoder_layers=24,
            encoder_attention_heads=16,
            encoder_ffn_dim=4096,
            num_mel_bins=80,
            max_source_positions=1500,
            dropout=0.0,
            attention_dropout=0.0,
            activation_dropout=0.0,
            activation_function="gelu",
        )
        self.encoder = WhisperEncoder(config)
        missing, unexpected = self.encoder.load_state_dict(_gguf_to_whisper_state(reader), strict=True)
        if missing or unexpected:
            raise RuntimeError(f"audio state mismatch: missing={missing}, unexpected={unexpected}")
        self.linear1_weight = torch.from_numpy(_tensor(reader, "audio_projector.linear1.weight"))
        self.linear1_bias = torch.from_numpy(_tensor(reader, "audio_projector.linear1.bias"))
        del reader

        dtype = torch.float16 if self.device.type == "mps" else torch.float32
        self.dtype = dtype
        self.encoder.to(device=self.device, dtype=dtype).eval()
        self.encoder.requires_grad_(False)
        self.linear1_weight = self.linear1_weight.to(self.device, dtype=dtype)
        self.linear1_bias = self.linear1_bias.to(self.device, dtype=dtype)
        self.extractor = WhisperFeatureExtractor(
            feature_size=80,
            sampling_rate=SAMPLE_RATE,
            hop_length=160,
            chunk_length=30,
            n_fft=400,
            padding_value=0.0,
            return_attention_mask=True,
        )

    def _encode_variable_length(self, mel):
        """WhisperEncoder.forward without its artificial 30-second assertion."""
        import torch.nn.functional as F

        hidden = F.gelu(self.encoder.conv1(mel))
        hidden = F.gelu(self.encoder.conv2(hidden)).permute(0, 2, 1)
        positions = self.encoder.embed_positions.weight[: hidden.shape[1]]
        hidden = hidden + positions
        for layer in self.encoder.layers:
            hidden = layer(hidden, None)
        return self.encoder.layer_norm(hidden)

    def __call__(self, waveform: np.ndarray) -> np.ndarray:
        import torch.nn.functional as F

        batch = self.extractor(
            waveform,
            sampling_rate=SAMPLE_RATE,
            padding="max_length",
            return_attention_mask=True,
            return_tensors="pt",
        )
        frame_count = int(batch.attention_mask.sum().item())
        mel = batch.input_features[:, :, :frame_count].to(self.device, dtype=self.dtype)
        with self.torch.inference_mode():
            states = self._encode_variable_length(mel)
            hidden = F.relu(F.linear(states, self.linear1_weight, self.linear1_bias))
            hidden = F.avg_pool1d(hidden.transpose(1, 2), POOL_STEP, POOL_STEP).transpose(1, 2)
        expected = ((frame_count - 1) // 2 + 1 - POOL_STEP) // POOL_STEP + 1
        hidden = hidden[:, :expected]
        return hidden[0].float().cpu().numpy()


def _safe_id(value: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")[:80]
    digest = hashlib.sha1(value.encode()).hexdigest()[:10]
    return f"{stem}-{digest}" if stem else digest


def _read_audio(audio: dict) -> tuple[np.ndarray, int]:
    import soundfile as sf

    source = io.BytesIO(audio["bytes"]) if audio.get("bytes") else audio["path"]
    waveform, rate = sf.read(source, dtype="float32", always_2d=False)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly

        divisor = math.gcd(rate, SAMPLE_RATE)
        waveform = resample_poly(waveform, SAMPLE_RATE // divisor, rate // divisor).astype(np.float32)
        rate = SAMPLE_RATE
    return np.asarray(waveform, dtype=np.float32), rate


def command_precompute(args) -> None:
    from datasets import Audio, load_dataset

    split_slug = args.split.replace(".", "_")
    output = args.cache_dir / split_slug
    features_dir = output / "features"
    manifest = output / "manifest.jsonl"
    features_dir.mkdir(parents=True, exist_ok=True)

    completed = set()
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            if line.strip():
                completed.add(json.loads(line)["id"])

    print(f"loading LibriSpeech clean/{args.split} as a stream", flush=True)
    dataset = load_dataset("openslr/librispeech_asr", "clean", split=args.split, streaming=True)
    dataset = dataset.cast_column("audio", Audio(decode=False))
    if args.shuffle_buffer:
        dataset = dataset.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)

    device = args.device
    if device == "auto":
        import torch

        device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"loading F16 audio GGUF on {device}", flush=True)
    front_end = AudioFrontEnd(device)

    written = 0
    seen = 0
    started = time.time()
    with manifest.open("a", buffering=1) as out:
        for row in dataset:
            seen += 1
            item_id = str(row.get("id") or row.get("file") or seen)
            if item_id in completed:
                continue
            waveform, rate = _read_audio(row["audio"])
            seconds = len(waveform) / rate
            if seconds < args.min_seconds or seconds > args.max_seconds:
                continue
            features = front_end(waveform)
            feature_name = _safe_id(item_id) + ".npy"
            feature_path = features_dir / feature_name
            np.save(feature_path, features.astype(np.float16))
            record = {
                "id": item_id,
                "text": str(row["text"]).strip(),
                "seconds": seconds,
                "frames": int(features.shape[0]),
                "feature": str(feature_path.relative_to(output)),
                "split": args.split,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            if written == 1 or written % args.log_every == 0:
                elapsed = time.time() - started
                print(
                    f"cached {written} new / {seen} seen: {item_id}, {seconds:.2f}s -> {features.shape}; "
                    f"{elapsed / written:.2f}s/example",
                    flush=True,
                )
            if args.max_examples and written >= args.max_examples:
                break
    print(
        f"done: {written} new examples in {time.time() - started:.1f}s; manifest={manifest}",
        flush=True,
    )
    # On current macOS/PyTorch, destroying this 24-layer F16 MPS module can
    # wait indefinitely in Metal teardown after every output file is safely
    # closed.  A precompute invocation owns no reusable process state.
    if device == "mps":
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def _manifest_examples(cache_dir: Path, split: str) -> list[dict]:
    root = cache_dir / split.replace(".", "_")
    manifest = root / "manifest.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(f"missing {manifest}; run precompute first")
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    for row in rows:
        row["feature"] = root / row["feature"]
    return rows


def _manifest_examples_many(cache_dir: Path, split_spec: str) -> list[dict]:
    """Load a comma-separated cache mix while retaining source provenance."""
    legacy_provenance = {
        "fleurs": ("fleurs:en_us", "google/fleurs", "CC-BY-4.0"),
        "train_fleurs": ("fleurs:en_us", "google/fleurs", "CC-BY-4.0"),
        "validation_fleurs": ("fleurs:en_us", "google/fleurs", "CC-BY-4.0"),
        "minds14": ("minds14:en", "PolyAI/minds14", "CC-BY-4.0"),
        "train_minds14": ("minds14:en", "PolyAI/minds14", "CC-BY-4.0"),
        "validation_minds14": ("minds14:en", "PolyAI/minds14", "CC-BY-4.0"),
        "librispeech_other": (
            "librispeech:other",
            "openslr/librispeech_asr",
            "CC-BY-4.0",
        ),
        "train_librispeech_other": (
            "librispeech:other",
            "openslr/librispeech_asr",
            "CC-BY-4.0",
        ),
        "validation_librispeech_other": (
            "librispeech:other",
            "openslr/librispeech_asr",
            "CC-BY-4.0",
        ),
        "voxpopuli": ("voxpopuli:en", "facebook/voxpopuli", "CC0"),
        "train_voxpopuli": ("voxpopuli:en", "facebook/voxpopuli", "CC0"),
        "validation_voxpopuli": ("voxpopuli:en", "facebook/voxpopuli", "CC0"),
    }
    rows = []
    for split in (item.strip() for item in split_spec.split(",")):
        if not split:
            continue
        split_rows = _manifest_examples(cache_dir, split)
        provenance = legacy_provenance.get(
            split,
            (f"librispeech:{split}", "openslr/librispeech_asr", "CC-BY-4.0"),
        )
        for row in split_rows:
            row.setdefault("source", provenance[0])
            row.setdefault("dataset", provenance[1])
            # Older cache builders used British spelling. Normalize it at
            # load time while leaving their append-only manifests untouched.
            row.setdefault("license", row.get("licence", provenance[2]))
        rows.extend(split_rows)
    return rows


def _parse_dataset_weights(spec: str) -> dict[str, float]:
    """Parse ``dataset=weight`` pairs used by weighted dataset replay."""
    result: dict[str, float] = {}
    for item in (part.strip() for part in spec.split(",")):
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"expected dataset=weight, got {item!r}")
        name, raw_weight = item.rsplit("=", 1)
        name = name.strip()
        if not name or name in result:
            raise ValueError(f"empty or duplicate dataset in {item!r}")
        weight = float(raw_weight)
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"dataset weight must be positive, got {item!r}")
        result[name] = weight
    return result


def _load_mlx_backbone(model_path: Path, embedding_gguf: Path | None = None):
    from mlx_lm import load

    if not model_path.exists():
        raise FileNotFoundError(
            f"MLX model not found at {model_path}. Convert the local Gemma snapshot first; "
            "see --help for the exact command."
        )
    print(f"loading frozen Gemma from {model_path}", flush=True)
    model, tokenizer = load(str(model_path), lazy=False)
    if embedding_gguf is not None:
        import mlx.core as mx
        import mlx.nn as nn
        from gguf import GGUFReader
        from gguf.quants import dequantize

        print(f"replacing tied embedding with dequantized {embedding_gguf}", flush=True)
        reader = GGUFReader(str(embedding_gguf), "r")
        tensor = next(t for t in reader.tensors if t.name == "token_embd.weight")
        table = dequantize(tensor.data, tensor.tensor_type).astype(np.float16)
        if table.shape != (262_144, OUT_DIM):
            raise ValueError(f"unexpected GGUF embedding shape {table.shape}")
        embedding = nn.Embedding(table.shape[0], table.shape[1])
        embedding.weight = mx.array(table)
        model.language_model.model.embed_tokens = embedding
        mx.eval(embedding.weight)
        del table
        print("installed GGUF table as tied input embedding / output head", flush=True)
    model.freeze()
    model.eval()
    return model, tokenizer


def _render_parts(tokenizer) -> tuple[list[int], list[int], list[int]]:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": AUDIO_MARKER}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if AUDIO_MARKER not in rendered:
        raise RuntimeError("audio marker disappeared from Gemma chat template")
    prefix, suffix = rendered.split(AUDIO_MARKER, 1)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    closing_ids = tokenizer.encode("<turn|>\n", add_special_tokens=False)
    return prefix_ids, suffix_ids, closing_ids


def command_train(args) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    train_rows = _manifest_examples_many(args.cache_dir, args.train_split)
    validation_rows = _manifest_examples_many(
        args.cache_dir, args.validation_split
    )
    if args.max_train_examples:
        train_rows = train_rows[: args.max_train_examples]
    if not train_rows:
        raise RuntimeError("training manifest is empty")
    source_counts: dict[str, int] = {}
    for row in train_rows:
        source = str(row.get("source", "unknown"))
        source_counts[source] = source_counts.get(source, 0) + 1
    print(
        "training sources: " + json.dumps(source_counts, sort_keys=True),
        flush=True,
    )

    backbone, tokenizer = _load_mlx_backbone(args.model, args.embedding_gguf)
    prefix_ids, suffix_ids, closing_ids = _render_parts(tokenizer)
    initial_weight, initial_bias = initial_adapter()
    saved_residual = None
    start_step = 0
    if args.resume:
        with np.load(args.resume, allow_pickle=False) as saved:
            initial_weight = saved["weight"].astype(np.float32)
            initial_bias = saved["bias"].astype(np.float32)
            start_step = int(saved["step"]) if "step" in saved else 0
            if "residual_down_weight" in saved:
                saved_residual = {
                    "down_weight": saved["residual_down_weight"].astype(np.float32),
                    "down_bias": saved["residual_down_bias"].astype(np.float32),
                    "up_weight": saved["residual_up_weight"].astype(np.float32),
                }

    residual_dim = args.residual_dim
    if residual_dim < 0:
        raise ValueError("--residual-dim must be non-negative")
    if saved_residual is not None:
        inferred_dim = int(saved_residual["down_weight"].shape[0])
        if residual_dim not in (0, inferred_dim):
            raise ValueError(
                f"--residual-dim {residual_dim} does not match checkpoint {inferred_dim}"
            )
        residual_dim = inferred_dim
    residual_init = None
    if residual_dim and saved_residual is None:
        init_rng = np.random.default_rng(args.seed)
        residual_init = {
            "down_weight": (
                init_rng.standard_normal((residual_dim, IN_DIM), dtype=np.float32)
                / math.sqrt(IN_DIM)
            ),
            "down_bias": np.zeros(residual_dim, dtype=np.float32),
            # A zero output projection makes the new adapter exactly equal to
            # the proven linear adapter at step zero while allowing gradients
            # to reach the output projection on the first update.
            "up_weight": np.zeros((OUT_DIM, residual_dim), dtype=np.float32),
        }

    anchor_weight = None
    anchor_bias = None
    anchor_datasets = {
        item.strip() for item in args.anchor_datasets.split(",") if item.strip()
    }
    teacher_sources = {
        item.strip() for item in args.teacher_sources.split(",") if item.strip()
    }
    if args.anchor_weight < 0:
        raise ValueError("--anchor-weight must be non-negative")
    if args.teacher_logit_weight < 0:
        raise ValueError("--teacher-logit-weight must be non-negative")
    if args.early_token_count < 0:
        raise ValueError("--early-token-count must be non-negative")
    if not math.isfinite(args.early_token_weight) or args.early_token_weight <= 0:
        raise ValueError("--early-token-weight must be positive and finite")
    if args.anchor_weight and not args.anchor_adapter:
        raise ValueError("--anchor-adapter is required when --anchor-weight is positive")
    if args.teacher_logit_weight and not args.anchor_adapter:
        raise ValueError(
            "--anchor-adapter is required when --teacher-logit-weight is positive"
        )
    if args.anchor_adapter:
        with np.load(args.anchor_adapter, allow_pickle=False) as anchor:
            anchor_weight_np = anchor["weight"].astype(np.float32)
            anchor_bias_np = anchor["bias"].astype(np.float32)
        if (
            anchor_weight_np.shape != (OUT_DIM, IN_DIM)
            or anchor_bias_np.shape != (OUT_DIM,)
        ):
            raise ValueError(
                "bad anchor adapter shapes: "
                f"weight={anchor_weight_np.shape}, bias={anchor_bias_np.shape}"
            )
        anchor_weight = mx.array(anchor_weight_np)
        anchor_bias = mx.array(anchor_bias_np)
        mx.eval(anchor_weight, anchor_bias)
        print(
            f"embedding anchor: {args.anchor_adapter}, weight={args.anchor_weight:g}, "
            f"datasets={sorted(anchor_datasets) if anchor_datasets else 'all'}",
            flush=True,
        )
        if args.teacher_logit_weight:
            print(
                f"teacher KL weight={args.teacher_logit_weight:g}, "
                f"sources={sorted(teacher_sources) if teacher_sources else 'all'}",
                flush=True,
            )
    if args.early_token_count and args.early_token_weight != 1.0:
        print(
            "early transcript objective: "
            f"first {args.early_token_count} tokens weighted "
            f"{args.early_token_weight:g}x",
            flush=True,
        )

    class Adapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(IN_DIM, OUT_DIM, bias=True)
            self.proj.weight = mx.array(initial_weight)
            self.proj.bias = mx.array(initial_bias)
            if args.freeze_base_adapter:
                self.proj.freeze()
            self.residual_down = None
            self.residual_up = None
            if residual_dim:
                values = saved_residual or residual_init
                self.residual_down = nn.Linear(IN_DIM, residual_dim, bias=True)
                self.residual_down.weight = mx.array(values["down_weight"])
                self.residual_down.bias = mx.array(values["down_bias"])
                self.residual_up = nn.Linear(residual_dim, OUT_DIM, bias=False)
                self.residual_up.weight = mx.array(values["up_weight"])

        def __call__(self, x):
            output = self.proj(x)
            if self.residual_down is not None:
                output = output + self.residual_up(nn.gelu(self.residual_down(x)))
            return output

    class AlignmentModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.adapter = Adapter()
            self.backbone.freeze()

        def logits_for_targets(self, ids, input_embeddings, first_target: int, target_count: int):
            # mlx_lm's Gemma wrapper is gemma4.Model -> gemma4_text.Model.
            lm = self.backbone.language_model
            hidden = lm.model(ids, input_embeddings=input_embeddings)
            hidden = hidden[:, first_target - 1 : first_target - 1 + target_count]
            if lm.tie_word_embeddings:
                logits = lm.model.embed_tokens.as_linear(hidden)
            else:
                logits = lm.lm_head(hidden)
            if lm.final_logit_softcapping is not None:
                cap = lm.final_logit_softcapping
                logits = mx.tanh(logits / cap) * cap
            return logits

    alignment = AlignmentModel()
    optimizer = optim.AdamW(learning_rate=args.learning_rate, weight_decay=args.weight_decay)
    sqrt_hidden = math.sqrt(OUT_DIM)

    def make_example(row):
        cached = np.load(row["feature"]).astype(np.float32)
        if cached.ndim != 2 or cached.shape[1] != IN_DIM:
            raise ValueError(f"bad cached feature {row['feature']}: {cached.shape}")
        text_ids = tokenizer.encode(row["text"], add_special_tokens=False)[: args.max_target_tokens]
        if args.sequence_length:
            available = args.sequence_length - len(prefix_ids) - len(cached) - len(suffix_ids) - len(closing_ids)
            if available < 1:
                raise ValueError(
                    f"sequence length {args.sequence_length} cannot hold {len(cached)} audio frames in {row['id']}"
                )
            text_ids = text_ids[:available]
        target_ids = text_ids + closing_ids
        early_token_count = min(args.early_token_count, len(text_ids))
        all_ids = prefix_ids + [0] * len(cached) + suffix_ids + target_ids
        if args.sequence_length:
            all_ids += [0] * (args.sequence_length - len(all_ids))
        ids = mx.array(all_ids, dtype=mx.int32)[None, :]
        # Text ids use the normal unscaled embedding.  MLX multiplies the whole
        # input by sqrt(hidden), while llama.cpp deliberately does not scale raw
        # multimodal embeddings, so divide only audio by sqrt(hidden) here.
        token_embeddings = alignment.backbone.language_model.model.embed_tokens(ids)
        cached_array = mx.array(cached)
        audio_raw = alignment.adapter(cached_array)
        should_anchor = (
            anchor_weight is not None
            and args.anchor_weight > 0
            and (
                not anchor_datasets
                or str(row.get("dataset", row.get("source", "unknown")))
                in anchor_datasets
            )
        )
        should_distill = (
            anchor_weight is not None
            and args.teacher_logit_weight > 0
            and (
                not teacher_sources
                or str(row.get("source", "unknown")) in teacher_sources
            )
        )
        if should_anchor or should_distill:
            anchor_audio = mx.matmul(cached_array, anchor_weight.T) + anchor_bias
        if should_anchor:
            anchor_loss = mx.mean(mx.square(audio_raw - anchor_audio))
        else:
            anchor_loss = mx.array(0.0)
        audio = audio_raw / sqrt_hidden
        start = len(prefix_ids)
        input_embeddings = mx.concatenate(
            [token_embeddings[:, :start], audio[None, :], token_embeddings[:, start + len(cached) :]], axis=1
        )
        teacher_embeddings = None
        if should_distill:
            teacher_audio = anchor_audio / sqrt_hidden
            teacher_embeddings = mx.concatenate(
                [
                    token_embeddings[:, :start],
                    teacher_audio[None, :],
                    token_embeddings[:, start + len(cached) :],
                ],
                axis=1,
            )
        first_target = len(prefix_ids) + len(cached) + len(suffix_ids)
        return (
            ids,
            input_embeddings,
            mx.array(target_ids, dtype=mx.int32)[None, :],
            first_target,
            anchor_loss,
            teacher_embeddings,
            early_token_count,
        )

    def loss_components(module, row):
        (
            ids,
            embeddings,
            targets,
            first_target,
            anchor_loss,
            teacher_embeddings,
            early_token_count,
        ) = make_example(row)
        logits = module.logits_for_targets(ids, embeddings, first_target, targets.shape[1])
        losses = nn.losses.cross_entropy(logits, targets, reduction="none")
        standard_ce = losses.mean()
        if early_token_count and args.early_token_weight != 1.0:
            token_weights = np.ones((1, targets.shape[1]), dtype=np.float32)
            token_weights[:, :early_token_count] = args.early_token_weight
            token_weights = mx.array(token_weights)
            objective_ce = mx.sum(losses * token_weights) / mx.sum(token_weights)
        else:
            objective_ce = standard_ce
        teacher_kl = mx.array(0.0)
        if teacher_embeddings is not None:
            teacher_logits = module.logits_for_targets(
                ids, teacher_embeddings, first_target, targets.shape[1]
            )
            teacher_log_probs = teacher_logits - mx.logsumexp(
                teacher_logits, axis=-1, keepdims=True
            )
            teacher_probs = mx.stop_gradient(mx.exp(teacher_log_probs))
            teacher_log_probs = mx.stop_gradient(teacher_log_probs)
            student_log_probs = logits - mx.logsumexp(
                logits, axis=-1, keepdims=True
            )
            teacher_kl = mx.mean(
                mx.sum(
                    teacher_probs * (teacher_log_probs - student_log_probs),
                    axis=-1,
                )
            )
        return objective_ce, standard_ce, anchor_loss, teacher_kl, targets.shape[1]

    def loss_fn(module, row):
        objective_ce, _, anchor_loss, teacher_kl, token_count = loss_components(
            module, row
        )
        total = (
            objective_ce
            + args.anchor_weight * anchor_loss
            + args.teacher_logit_weight * teacher_kl
        )
        return total, token_count

    loss_and_grad = nn.value_and_grad(alignment, loss_fn)
    rng = random.Random(args.seed)
    step = start_step
    started = time.time()
    rolling = []
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def residual_checkpoint_fields() -> dict[str, object]:
        fields: dict[str, object] = {
            "residual_dim": residual_dim,
            "freeze_base_adapter": args.freeze_base_adapter,
        }
        if residual_dim:
            fields.update(
                {
                    "residual_activation": "gelu",
                    "residual_down_weight": np.array(
                        alignment.adapter.residual_down.weight
                    ),
                    "residual_down_bias": np.array(
                        alignment.adapter.residual_down.bias
                    ),
                    "residual_up_weight": np.array(
                        alignment.adapter.residual_up.weight
                    ),
                }
            )
        return fields

    last_loss = float("nan")
    source_groups: dict[str, list[dict]] = {}
    for row in train_rows:
        if args.sampling in ("balanced-dataset", "weighted-dataset"):
            group = str(row.get("dataset", row.get("source", "unknown")))
        else:
            group = str(row.get("source", "unknown"))
        source_groups.setdefault(group, []).append(row)
    source_names = sorted(source_groups)
    sampling_weights = None
    if args.sampling == "weighted-dataset":
        parsed_weights = _parse_dataset_weights(args.dataset_weights)
        missing = sorted(set(source_names) - set(parsed_weights))
        unknown = sorted(set(parsed_weights) - set(source_names))
        if missing or unknown:
            raise ValueError(
                "dataset weights must name every training dataset exactly; "
                f"missing={missing}, unknown={unknown}"
            )
        sampling_weights = [parsed_weights[name] for name in source_names]
        print(
            "sampling weights: "
            + json.dumps(dict(zip(source_names, sampling_weights)), sort_keys=True),
            flush=True,
        )
    while step < args.max_steps:
        if args.sampling in ("balanced-source", "balanced-dataset"):
            epoch_rows = [
                rng.choice(source_groups[rng.choice(source_names)])
                for _ in range(len(train_rows))
            ]
        elif args.sampling == "weighted-dataset":
            epoch_rows = [
                rng.choice(source_groups[rng.choices(source_names, weights=sampling_weights, k=1)[0]])
                for _ in range(len(train_rows))
            ]
        else:
            epoch_rows = list(train_rows)
            rng.shuffle(epoch_rows)
        for row in epoch_rows:
            (loss, token_count), grads = loss_and_grad(alignment, row)
            optimizer.update(alignment, grads)
            mx.eval(alignment.parameters(), optimizer.state, loss)
            step += 1
            value = float(loss.item())
            last_loss = value
            rolling.append(value)
            rolling = rolling[-args.log_every :]
            if step == 1 or step % args.log_every == 0:
                print(
                    f"step {step}/{args.max_steps} loss={value:.4f} avg={sum(rolling)/len(rolling):.4f} "
                    f"tokens={token_count} elapsed={time.time() - started:.1f}s",
                    flush=True,
                )
            if step % args.save_every == 0 or step == args.max_steps:
                save_training_checkpoint(
                    args,
                    np.array(alignment.adapter.proj.weight),
                    np.array(alignment.adapter.proj.bias),
                    step=step,
                    learning_rate=args.learning_rate,
                    train_loss=value,
                    sampling=args.sampling,
                    dataset_weights=args.dataset_weights,
                    anchor_adapter=(
                        str(args.anchor_adapter) if args.anchor_adapter else None
                    ),
                    anchor_weight=args.anchor_weight,
                    anchor_datasets=args.anchor_datasets,
                    teacher_logit_weight=args.teacher_logit_weight,
                    teacher_sources=args.teacher_sources,
                    early_token_count=args.early_token_count,
                    early_token_weight=args.early_token_weight,
                    source_counts=json.dumps(source_counts, sort_keys=True),
                    model=str(args.model),
                    embedding_gguf=str(args.embedding_gguf) if args.embedding_gguf else None,
                    **residual_checkpoint_fields(),
                )
                print(f"checkpoint {args.output}", flush=True)
            if step >= args.max_steps:
                break

    # A small held-out CE is deterministic and catches template/export regressions.
    eval_losses = []
    eval_objective_losses = []
    eval_anchor_losses = []
    eval_teacher_losses = []
    validation_groups: dict[str, list[dict]] = {}
    for row in validation_rows:
        group = str(row.get("dataset", row.get("source", "unknown")))
        validation_groups.setdefault(group, []).append(row)
    eval_rows = []
    while len(eval_rows) < min(args.eval_examples, len(validation_rows)):
        added = False
        for group in sorted(validation_groups):
            index = len(eval_rows) // max(1, len(validation_groups))
            if index < len(validation_groups[group]):
                eval_rows.append(validation_groups[group][index])
                added = True
                if len(eval_rows) >= args.eval_examples:
                    break
        if not added:
            break
    for row in eval_rows:
        objective_ce, standard_ce, anchor_loss, teacher_kl, _ = loss_components(
            alignment, row
        )
        mx.eval(objective_ce, standard_ce, anchor_loss, teacher_kl)
        eval_objective_losses.append(float(objective_ce.item()))
        eval_losses.append(float(standard_ce.item()))
        eval_anchor_losses.append(float(anchor_loss.item()))
        eval_teacher_losses.append(float(teacher_kl.item()))
    if eval_losses:
        validation_ce = sum(eval_losses) / len(eval_losses)
        print(f"validation CE ({len(eval_losses)} examples): {validation_ce:.4f}")
        if args.early_token_count and args.early_token_weight != 1.0:
            print(
                "validation weighted objective: "
                f"{sum(eval_objective_losses) / len(eval_objective_losses):.4f}"
            )
        print(
            "validation anchor MSE: "
            f"{sum(eval_anchor_losses) / len(eval_anchor_losses):.8f}"
        )
        print(
            "validation teacher KL: "
            f"{sum(eval_teacher_losses) / len(eval_teacher_losses):.8f}"
        )
        save_training_checkpoint(
            args,
            np.array(alignment.adapter.proj.weight),
            np.array(alignment.adapter.proj.bias),
            step=step,
            learning_rate=args.learning_rate,
            train_loss=last_loss,
            validation_ce=validation_ce,
            sampling=args.sampling,
            dataset_weights=args.dataset_weights,
            anchor_adapter=(
                str(args.anchor_adapter) if args.anchor_adapter else None
            ),
            anchor_weight=args.anchor_weight,
            anchor_datasets=args.anchor_datasets,
            teacher_logit_weight=args.teacher_logit_weight,
            teacher_sources=args.teacher_sources,
            early_token_count=args.early_token_count,
            early_token_weight=args.early_token_weight,
            source_counts=json.dumps(source_counts, sort_keys=True),
            model=str(args.model),
            embedding_gguf=str(args.embedding_gguf) if args.embedding_gguf else None,
            sequence_length=args.sequence_length,
            **residual_checkpoint_fields(),
        )


def command_probe(args) -> None:
    """Greedy-decode cached audio through the same MLX embedding path used for CE."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.generate import generate_step

    rows = _manifest_examples(args.cache_dir, args.split)
    row = rows[args.index]
    backbone, tokenizer = _load_mlx_backbone(args.model)
    prefix_ids, suffix_ids, _ = _render_parts(tokenizer)
    saved = np.load(args.adapter)

    class Adapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(IN_DIM, OUT_DIM, bias=True)
            self.proj.weight = mx.array(saved["weight"].astype(np.float32))
            self.proj.bias = mx.array(saved["bias"].astype(np.float32))

        def __call__(self, x):
            return self.proj(x)

    adapter = Adapter()
    cached = np.load(row["feature"]).astype(np.float32)
    ids_list = prefix_ids + [0] * len(cached) + suffix_ids
    ids = mx.array(ids_list, dtype=mx.int32)
    token_embeddings = backbone.language_model.model.embed_tokens(ids[None, :])[0]
    audio = adapter(mx.array(cached)) / math.sqrt(OUT_DIM)
    start = len(prefix_ids)
    embeddings = mx.concatenate(
        [token_embeddings[:start], audio, token_embeddings[start + len(cached) :]], axis=0
    )
    generated = []
    for token, _ in generate_step(
        ids,
        backbone,
        input_embeddings=embeddings,
        max_tokens=args.max_tokens,
    ):
        if token in (1, 106):
            break
        generated.append(token)
    print("id:", row["id"])
    print("expected:", row["text"])
    print("generated:", tokenizer.decode(generated, skip_special_tokens=True).strip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Prepare the recommended 4-bit frozen backbone with:\n"
            "  .venv/bin/python train_audio_adapter.py convert\n"
            "Then export a trained checkpoint with:\n"
            "  .venv/bin/python surgery.py --adapter ~/models/gemma-audio-adapter/adapter_trained.npz"
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    init = commands.add_parser("init", help="write the W_fwd-composed initialization")
    init.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT)
    init.set_defaults(func=command_init)

    conversion = commands.add_parser("convert", help="quantize the local Gemma snapshot for MLX training")
    conversion.add_argument("--hf-model", type=Path, default=GEMMA_HF)
    conversion.add_argument("--output", type=Path, default=GEMMA_MLX)
    conversion.add_argument("--bits", type=int, default=4)
    conversion.add_argument("--group-size", type=int, default=64)
    conversion.set_defaults(func=command_convert)

    pre = commands.add_parser("precompute", help="cache frozen APM features from LibriSpeech")
    pre.add_argument("--split", default="train.100", choices=["train.100", "validation", "test"])
    pre.add_argument("--cache-dir", type=Path, default=WORK / "cache")
    pre.add_argument("--max-examples", type=int, default=0, help="0 means the whole split")
    pre.add_argument("--min-seconds", type=float, default=0.3)
    pre.add_argument("--max-seconds", type=float, default=10.0)
    pre.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    pre.add_argument("--shuffle-buffer", type=int, default=0)
    pre.add_argument("--seed", type=int, default=7)
    pre.add_argument("--log-every", type=int, default=10)
    pre.set_defaults(func=command_precompute)

    train = commands.add_parser("train", help="train linear2 through frozen Gemma transcript CE")
    train.add_argument("--cache-dir", type=Path, default=WORK / "cache")
    train.add_argument(
        "--train-split",
        default="train.100",
        help="one cache split or a comma-separated source mix",
    )
    train.add_argument(
        "--validation-split",
        default="validation",
        help="one cache split or a comma-separated evaluation mix",
    )
    train.add_argument("--model", type=Path, default=GEMMA_MLX)
    train.add_argument(
        "--embedding-gguf",
        type=Path,
        default=None,
        help="replace MLX's tied embedding/output table with this dequantized GGUF table",
    )
    train.add_argument("--output", type=Path, default=WORK / "adapter_trained.npz")
    train.add_argument("--resume", type=Path)
    train.add_argument(
        "--residual-dim",
        type=int,
        default=0,
        help="GELU residual bottleneck width; 0 keeps the native linear adapter",
    )
    train.add_argument(
        "--freeze-base-adapter",
        action="store_true",
        help="train only the residual while preserving the resumed linear map exactly",
    )
    train.add_argument("--max-steps", type=int, default=1000)
    train.add_argument("--max-train-examples", type=int, default=0)
    train.add_argument("--max-target-tokens", type=int, default=96)
    train.add_argument(
        "--sequence-length",
        type=int,
        default=224,
        help="right-pad after the supervised answer so the frozen transformer keeps one compile shape; 0 disables",
    )
    train.add_argument("--learning-rate", type=float, default=2e-5)
    train.add_argument("--weight-decay", type=float, default=0.0)
    train.add_argument(
        "--sampling",
        choices=(
            "uniform-example",
            "balanced-source",
            "balanced-dataset",
            "weighted-dataset",
        ),
        default="uniform-example",
        help="select examples uniformly or control source/dataset replay",
    )
    train.add_argument(
        "--dataset-weights",
        default="",
        help=(
            "comma-separated dataset=weight pairs required by weighted-dataset; "
            "all datasets in --train-split must be named"
        ),
    )
    train.add_argument(
        "--anchor-adapter",
        type=Path,
        help="frozen proven adapter whose audio embeddings constrain retention",
    )
    train.add_argument(
        "--anchor-weight",
        type=float,
        default=0.0,
        help="multiplier for mean squared audio-embedding drift from the anchor",
    )
    train.add_argument(
        "--anchor-datasets",
        default="",
        help="comma-separated datasets to anchor; empty anchors every training row",
    )
    train.add_argument(
        "--teacher-logit-weight",
        type=float,
        default=0.0,
        help="KL weight for matching the frozen adapter's Gemma token distribution",
    )
    train.add_argument(
        "--teacher-sources",
        default="",
        help="comma-separated manifest sources to distill; empty distills every row",
    )
    train.add_argument(
        "--early-token-count",
        type=int,
        default=0,
        help=(
            "number of initial transcript tokens to emphasize; 0 preserves the "
            "ordinary mean transcript CE objective"
        ),
    )
    train.add_argument(
        "--early-token-weight",
        type=float,
        default=1.0,
        help="positive CE multiplier for the emphasized initial transcript tokens",
    )
    train.add_argument("--log-every", type=int, default=5)
    train.add_argument("--save-every", type=int, default=25)
    train.add_argument(
        "--no-step-checkpoints",
        dest="keep_step_checkpoints",
        action="store_false",
        help="overwrite only --output instead of also retaining step-numbered snapshots",
    )
    train.set_defaults(keep_step_checkpoints=True)
    train.add_argument("--eval-examples", type=int, default=8)
    train.add_argument("--seed", type=int, default=7)
    train.set_defaults(func=command_train)

    probe = commands.add_parser("probe", help="greedy-decode one cached utterance with a checkpoint")
    probe.add_argument("--cache-dir", type=Path, default=WORK / "cache")
    probe.add_argument("--split", default="validation")
    probe.add_argument("--index", type=int, default=0)
    probe.add_argument("--adapter", type=Path, default=WORK / "adapter_trained.npz")
    probe.add_argument("--model", type=Path, default=GEMMA_MLX)
    probe.add_argument("--max-tokens", type=int, default=96)
    probe.set_defaults(func=command_probe)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
