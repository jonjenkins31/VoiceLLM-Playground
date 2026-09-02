#!/usr/bin/env python3
"""Time and score the MLX Gemma audio adapter on the held-out cache."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import time
from collections import Counter
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT))
DEFAULT_CACHE = Path.home() / "models/gemma-audio-adapter/cache"
DEFAULT_MODEL = Path.home() / "models/gemma-4-E4B-it-4bit-mlx"
DEFAULT_ADAPTER = (
    Path.home()
    / "models/gemma-audio-adapter/adapter_sparse_vox1375_k022_b000.npz"
)


def _load_source():
    path = ROOT / "train_audio_adapter.py"
    spec = importlib.util.spec_from_file_location("audio_adapter_source", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def distance(reference: list[str], hypothesis: list[str]) -> int:
    row = list(range(len(hypothesis) + 1))
    for i, source in enumerate(reference, 1):
        nxt = [i]
        for j, target in enumerate(hypothesis, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j - 1] + (source != target)))
        row = nxt
    return row[-1]


def excess_repeated_ngrams(reference: str, hypothesis: str,
                           size: int = 4) -> int:
    """Count loops beyond repetitions that are present in the reference."""
    def grams(text: str) -> Counter:
        tokens = words(text)
        return Counter(
            tuple(tokens[index:index + size])
            for index in range(len(tokens) - size + 1)
        )

    expected, actual = grams(reference), grams(hypothesis)
    return sum(
        max(0, count - expected[gram])
        for gram, count in actual.items()
        if count > 1
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--split",
        default="validation",
        help="one cache split or a comma-separated evaluation mix",
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--repetition-context", type=int, default=20)
    parser.add_argument(
        "--max-ngram-occurrences",
        type=int,
        default=1,
        help="block a token n-gram after this many occurrences; 0 disables",
    )
    parser.add_argument("--loop-ngram-size", type=int, default=4)
    parser.add_argument("--word-loop-ngram-size", type=int, default=4)
    parser.add_argument("--word-max-ngram-occurrences", type=int, default=1)
    parser.add_argument(
        "--allow-thinking",
        action="store_true",
        help="allow Gemma's thinking control token (invalid for transcription)",
    )
    parser.add_argument(
        "--prompt-instruction",
        default="",
        help="fixed text placed after audio embeddings; never an ASR transcript",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=None,
        help="encode live WAVs with the shared MiniCPM audio front end instead of reading cached features",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    source = _load_source()
    if hasattr(source, "_manifest_examples_many"):
        all_rows = source._manifest_examples_many(args.cache_dir, args.split)
    else:
        all_rows = source._manifest_examples(args.cache_dir, args.split)
    rows = all_rows[args.start:args.start + args.n]

    load_started = time.perf_counter()
    model, tokenizer = source._load_mlx_backbone(args.model)
    load_s = time.perf_counter() - load_started
    front_end = None
    front_end_load_s = 0.0
    if args.audio_dir is not None:
        front_end_load_started = time.perf_counter()
        front_end = source.AudioFrontEnd("mps")
        front_end_load_s = time.perf_counter() - front_end_load_started
    if args.prompt_instruction:
        marker = source.AUDIO_MARKER
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": marker + "\n" + args.prompt_instruction}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prefix, suffix = rendered.split(marker, 1)
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    else:
        prefix_ids, suffix_ids, _ = source._render_parts(tokenizer)

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_logits_processors

    suppressed_control_ids = {
        int(tokenizer.convert_tokens_to_ids("<|think|>")): -1e9,
        int(tokenizer.convert_tokens_to_ids("<|channel>")): -1e9,
    }
    logit_bias = None if args.allow_thinking else suppressed_control_ids
    logits_processors = make_logits_processors(
        logit_bias=logit_bias,
        repetition_penalty=(args.repetition_penalty
                            if args.repetition_penalty != 1.0 else None),
        repetition_context_size=args.repetition_context,
    )
    if args.max_ngram_occurrences:
        from mlx_transcript_decoding import make_ngram_loop_blocker

        logits_processors.append(
            make_ngram_loop_blocker(
                args.loop_ngram_size, args.max_ngram_occurrences
            )
        )
    if args.word_loop_ngram_size:
        from mlx_transcript_decoding import make_word_ngram_loop_blocker

        logits_processors.append(
            make_word_ngram_loop_blocker(
                tokenizer,
                args.word_loop_ngram_size,
                args.word_max_ngram_occurrences,
            )
        )

    saved = np.load(args.adapter)

    class Adapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4096, 2560, bias=True)
            self.proj.weight = mx.array(saved["weight"].astype(np.float32))
            self.proj.bias = mx.array(saved["bias"].astype(np.float32))
            self.residual_down = None
            self.residual_up = None
            if "residual_down_weight" in saved:
                residual_dim = int(saved["residual_down_weight"].shape[0])
                self.residual_down = nn.Linear(4096, residual_dim, bias=True)
                self.residual_down.weight = mx.array(
                    saved["residual_down_weight"].astype(np.float32)
                )
                self.residual_down.bias = mx.array(
                    saved["residual_down_bias"].astype(np.float32)
                )
                self.residual_up = nn.Linear(residual_dim, 2560, bias=False)
                self.residual_up.weight = mx.array(
                    saved["residual_up_weight"].astype(np.float32)
                )

        def __call__(self, values):
            output = self.proj(values)
            if self.residual_down is not None:
                output = output + self.residual_up(
                    nn.gelu(self.residual_down(values))
                )
            return output

    adapter = Adapter()
    mx.eval(adapter.parameters())
    results = []
    total_edits = 0
    total_reference_words = 0
    exact = 0
    total_generated_tokens = 0
    total_excess_repeated_4grams = 0
    max_token_terminations = 0
    evaluation_started = time.perf_counter()

    for index, row in enumerate(rows):
        prepare_started = time.perf_counter()
        front_end_s = 0.0
        if front_end is None:
            cached = np.load(row["feature"]).astype(np.float32)
        else:
            import soundfile as sf

            wav_path = args.audio_dir / f"{row['id']}.wav"
            waveform, sample_rate = sf.read(wav_path, dtype="float32", always_2d=False)
            if sample_rate != 16_000:
                raise ValueError(f"expected 16 kHz audio, got {sample_rate} for {wav_path}")
            if waveform.ndim == 2:
                waveform = waveform.mean(axis=1)
            front_end_started = time.perf_counter()
            cached = front_end(np.asarray(waveform, dtype=np.float32))
            front_end_s = time.perf_counter() - front_end_started
        ids_list = prefix_ids + [0] * len(cached) + suffix_ids
        ids = mx.array(ids_list, dtype=mx.int32)
        token_embeddings = model.language_model.model.embed_tokens(ids[None, :])[0]
        audio = adapter(mx.array(cached)) / math.sqrt(2560)
        start = len(prefix_ids)
        embeddings = mx.concatenate(
            [
                token_embeddings[:start],
                audio,
                token_embeddings[start + len(cached) :],
            ],
            axis=0,
        )
        mx.eval(ids, embeddings)
        prepared = time.perf_counter()

        generated = []
        reached_eos = False
        first_token_s = None
        generation_started = time.perf_counter()
        for token, _ in generate_step(
            ids,
            model,
            input_embeddings=embeddings,
            max_tokens=args.max_tokens,
            logits_processors=logits_processors,
        ):
            now = time.perf_counter()
            if first_token_s is None:
                first_token_s = now - generation_started
            if token in (1, 106):
                reached_eos = True
                break
            generated.append(token)
        generation_finished = time.perf_counter()

        hypothesis = tokenizer.decode(generated, skip_special_tokens=True).strip()
        reference_tokens = words(row["text"])
        hypothesis_tokens = words(hypothesis)
        edits = distance(reference_tokens, hypothesis_tokens)
        total_edits += edits
        total_reference_words += len(reference_tokens)
        exact += int(reference_tokens == hypothesis_tokens)
        total_generated_tokens += len(generated)
        repeated = excess_repeated_ngrams(row["text"], hypothesis)
        total_excess_repeated_4grams += repeated
        max_token_terminations += int(not reached_eos)
        decode_after_first = max(
            0.0, (generation_finished - generation_started) - (first_token_s or 0.0)
        )
        results.append(
            {
                "id": row["id"],
                "source": row.get("source"),
                "dataset": row.get("dataset"),
                "license": row.get("license"),
                "reference": row["text"],
                "hypothesis": hypothesis,
                "edits": edits,
                "reference_words": len(reference_tokens),
                "audio_frames": int(cached.shape[0]),
                "generated_tokens": len(generated),
                "reached_eos": reached_eos,
                "excess_repeated_4grams": repeated,
                "front_end_s": round(front_end_s, 6),
                "prepare_s": round(prepared - prepare_started, 6),
                "ttft_s": round(first_token_s or 0.0, 6),
                "decode_after_first_s": round(decode_after_first, 6),
                "generation_s": round(generation_finished - generation_started, 6),
                "total_s": round(generation_finished - prepare_started, 6),
            }
        )
        if index < 5 or (index + 1) % 16 == 0:
            print(
                f"{index + 1}/{len(rows)} edits={edits} "
                f"prepare={prepared - prepare_started:.3f}s "
                f"ttft={first_token_s or 0.0:.3f}s "
                f"total={generation_finished - prepare_started:.3f}s",
                flush=True,
            )

    elapsed_s = time.perf_counter() - evaluation_started
    report = {
        "format": "gemma-mlx-audio-timing-v1",
        "architecture": {
            "graph": "cached_MiniCPM_frontend->linear2->Gemma_MLX_4bit",
            "cache_excludes_audio_encoder": front_end is None,
            "live_audio_front_end": front_end is not None,
            "transcript_runtime_handoff": False,
            "model": str(args.model.resolve()),
            "adapter": str(args.adapter.resolve()),
            "adapter_sha256": file_sha256(args.adapter),
            "adapter_residual_dim": (
                int(saved["residual_down_weight"].shape[0])
                if "residual_down_weight" in saved
                else 0
            ),
            "temperature": 0.0,
            "repetition_penalty": args.repetition_penalty,
            "repetition_context": args.repetition_context,
            "loop_ngram_size": args.loop_ngram_size,
            "max_ngram_occurrences": args.max_ngram_occurrences,
            "word_loop_ngram_size": args.word_loop_ngram_size,
            "word_max_ngram_occurrences": args.word_max_ngram_occurrences,
            "thinking_suppressed": not args.allow_thinking,
            "prompt_instruction": args.prompt_instruction,
        },
        "evaluation_data": {
            "split": args.split,
            "start": args.start,
            "requested_examples": args.n,
            "sources": sorted({
                str(row.get("source", "unknown")) for row in rows
            }),
            "licenses": sorted({
                str(row.get("license", "unknown")) for row in rows
            }),
        },
        "score": {
            "utterances": len(results),
            "reference_words": total_reference_words,
            "word_edits": total_edits,
            "wer": total_edits / max(1, total_reference_words),
            "word_retention": max(0.0, 1.0 - total_edits / max(1, total_reference_words)),
            "exact_utterances": exact,
            "exact_ratio": exact / max(1, len(results)),
            "generated_tokens": total_generated_tokens,
            "excess_repeated_4grams": total_excess_repeated_4grams,
            "utterances_without_eos": max_token_terminations,
            "model_load_s": round(load_s, 6),
            "front_end_load_s": round(front_end_load_s, 6),
            "evaluation_s": round(elapsed_s, 6),
        },
        "rows": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["score"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
