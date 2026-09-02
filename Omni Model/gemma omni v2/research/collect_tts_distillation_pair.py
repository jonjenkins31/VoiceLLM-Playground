#!/usr/bin/env python3
"""Collect one aligned Gemma -> MiniCPM speech-condition training example.

The teacher directory is a native llama.cpp-omni ``llm_debug/chunk_N`` dump.
It contains the exact Qwen token ids and 768-wide merged conditions that fed
the successful MiniCPM Talker.  The collector teacher-forces the same visible
text through Gemma, obtains Gemma's normalized final hidden states, aligns the
teacher conditions by character spans, and writes a compact NPZ.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from tts_condition_adapter import (
    GEMMA_HIDDEN,
    SPEECH_CONDITION,
    align_by_character_overlap,
    read_native_matrix,
)

DEFAULT_GEMMA = Path.home() / "models/gemma-4-e4b-it-mlx-full"
HF_CACHE = Path.home() / ".cache/huggingface/hub/models--openbmb--MiniCPM-o-4_5"


def cached_minicpm_snapshot() -> Path:
    snapshots = sorted((HF_CACHE / "snapshots").glob("*"))
    usable = [p for p in snapshots if (p / "tokenizer.json").is_file()]
    if not usable:
        raise FileNotFoundError("cached MiniCPM-o tokenizer snapshot not found")
    return usable[-1]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("teacher_dir", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--gemma", type=Path, default=DEFAULT_GEMMA)
    p.add_argument("--minicpm-tokenizer", type=Path,
                   default=cached_minicpm_snapshot())
    return p


def collect(args) -> dict:
    import mlx.core as mx
    from mlx_vlm.utils import load
    from transformers import AutoTokenizer

    teacher_dir = args.teacher_dir.resolve()
    text = (teacher_dir / "llm_text.txt").read_text().strip()
    if not text:
        raise ValueError(f"empty teacher text: {teacher_dir}")
    qwen_ids = np.asarray(
        [int(value) for value in (teacher_dir / "llm_token_ids.txt").read_text().split()],
        dtype=np.int32,
    )
    teacher = read_native_matrix(
        teacher_dir / "merged_embeddings.bin", expected_width=SPEECH_CONDITION
    )
    if len(qwen_ids) != len(teacher):
        raise ValueError(
            "teacher dump includes special-token filtering or multiple chunks; "
            f"got {len(qwen_ids)} ids and {len(teacher)} conditions"
        )

    qwen_tok = AutoTokenizer.from_pretrained(
        args.minicpm_tokenizer, trust_remote_code=True, local_files_only=True
    )
    qwen_encoded = qwen_tok(
        text, add_special_tokens=False, return_offsets_mapping=True
    )
    if qwen_encoded.input_ids != qwen_ids.tolist():
        raise ValueError(
            "teacher token ids do not match re-tokenized text; refusing a "
            "silently misaligned training pair"
        )
    qwen_offsets = [tuple(map(int, span)) for span in qwen_encoded.offset_mapping]

    started = time.perf_counter()
    model, processor = load(str(args.gemma))
    loaded = time.perf_counter()
    gemma_encoded = processor.tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True
    )
    gemma_ids = [int(value) for value in gemma_encoded.input_ids]
    gemma_offsets = [tuple(map(int, span)) for span in gemma_encoded.offset_mapping]
    ids = mx.array([gemma_ids])
    features = model.get_input_embeddings(input_ids=ids)
    embeds = getattr(
        features, "inputs_embeds", features[0] if isinstance(features, tuple) else features
    )
    per_layer = getattr(
        features, "per_layer_inputs",
        features[1] if isinstance(features, tuple) and len(features) > 1 else None,
    )
    result = model.language_model(
        inputs_embeds=embeds,
        per_layer_inputs=per_layer,
        return_hidden=True,
    )
    # return_hidden captures the final decoder block before the output RMSNorm.
    # Apply that exact norm so the adapter sees the same state used for logits.
    hidden = model.language_model.model.norm(result.hidden_states[-1])
    mx.eval(hidden)
    gemma_hidden = np.asarray(hidden[0], dtype=np.float32)
    if gemma_hidden.shape != (len(gemma_ids), GEMMA_HIDDEN):
        raise ValueError(f"unexpected Gemma hidden shape {gemma_hidden.shape}")

    aligned = align_by_character_overlap(teacher, qwen_offsets, gemma_offsets)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        gemma_hidden=gemma_hidden.astype(np.float16),
        target_condition=aligned.astype(np.float16),
        gemma_ids=np.asarray(gemma_ids, dtype=np.int32),
        qwen_ids=qwen_ids,
        gemma_offsets=np.asarray(gemma_offsets, dtype=np.int32),
        qwen_offsets=np.asarray(qwen_offsets, dtype=np.int32),
        text=np.asarray(text),
    )
    metadata = {
        "schema_version": 1,
        "text": text,
        "teacher_dir": str(teacher_dir),
        "gemma_model": str(args.gemma.resolve()),
        "gemma_tokens": len(gemma_ids),
        "qwen_tokens": len(qwen_ids),
        "gemma_hidden_shape": list(gemma_hidden.shape),
        "target_condition_shape": list(aligned.shape),
        "model_load_s": loaded - started,
        "collect_s": time.perf_counter() - loaded,
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main() -> int:
    args = parser().parse_args()
    print(json.dumps(collect(args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
