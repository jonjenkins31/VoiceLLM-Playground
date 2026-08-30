#!/usr/bin/env python3
"""Measure free-running held-out WER through native llama.cpp-omni + GGUF."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import sys
import threading
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parents[1]
FULL_DUPLEX = REPO / "Omni Model" / "Full Duplex"
DEFAULT_MODEL = Path.home() / "models/gemma-omni-yolo/gemma-4-E4B-it-Q4_K_M.gguf"
DEFAULT_AUDIO = Path.home() / "models/gemma-audio-adapter/native_validation_audio"
DEFAULT_REFERENCES = (
    REPO.parent / "jaeger_agent_omni/research/remapped_adapter_information_128_20260821.json"
)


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO)
    parser.add_argument("--references", type=Path, default=DEFAULT_REFERENCES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    reference_report = json.loads(args.references.read_text())
    rows = reference_report["rows"][: args.n]
    missing = [row["id"] for row in rows if not (args.audio_dir / f"{row['id']}.wav").exists()]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} validation WAVs; first={missing[0]}")

    sys.path.insert(0, str(FULL_DUPLEX))
    os.environ["OMNI_LLM_GGUF"] = str(args.model)
    import omni_duplex_gui as gui

    run_dir = args.out.parent / f"{args.out.stem}_runtime"
    run_dir.mkdir(parents=True, exist_ok=True)
    load_started = time.monotonic()
    engine = gui.OmniNative(
        args.model,
        run_dir,
        media_type=gui.MEDIA_AUDIO,
        language="en",
        duplex=False,
        use_tts=False,
    )
    model_load_s = time.monotonic() - load_started
    required = (
        engine.lib._has_audio_prompt_parts
        and engine.lib._has_context_reset
        and engine.lib._has_decode_config
    )
    if not required:
        engine.close()
        raise RuntimeError("native shim lacks prompt/reset/decode configuration ABI; rebuild it")

    engine.lib.omni_c_set_audio_prompt_parts(
        engine.ctx,
        b"<bos><|turn>user\n",
        b"<turn|>\n<|turn>model\n",
        1,
    )
    engine.lib.omni_c_configure_decode(
        engine.ctx, args.max_tokens, ctypes.c_float(0.0)
    )

    results = []
    total_edits = 0
    total_reference_words = 0
    exact = 0
    started = time.monotonic()
    try:
        for index, row in enumerate(rows):
            engine.lib.omni_c_reset_context(engine.ctx)
            wav = args.audio_dir / f"{row['id']}.wav"
            prefill_started = time.monotonic()
            if not engine.lib.omni_c_stream_prefill(engine.ctx, b"", 0):
                raise RuntimeError(f"system prefill failed for {row['id']}")
            if not engine.lib.omni_c_stream_prefill(engine.ctx, str(wav).encode(), 1):
                raise RuntimeError(f"audio prefill failed for {row['id']}")
            decode_started = time.monotonic()
            chunks = []
            buffer = ctypes.create_string_buffer(4096)
            decode_result = {"ok": False, "finished": None}

            def run_decode() -> None:
                decode_result["ok"] = bool(
                    engine.lib.omni_c_stream_decode(
                        engine.ctx, str(run_dir).encode(), index
                    )
                )
                decode_result["finished"] = time.monotonic()

            decode_thread = threading.Thread(target=run_decode)
            decode_thread.start()
            first_text_s = None
            while decode_thread.is_alive():
                while engine.lib.omni_c_pop_text(engine.ctx, buffer, len(buffer)):
                    fragment = buffer.value.decode(errors="replace")
                    if not fragment.startswith("__"):
                        if first_text_s is None:
                            first_text_s = time.monotonic() - decode_started
                        chunks.append(fragment)
                time.sleep(0.001)
            decode_thread.join()
            while engine.lib.omni_c_pop_text(engine.ctx, buffer, len(buffer)):
                fragment = buffer.value.decode(errors="replace")
                if not fragment.startswith("__"):
                    if first_text_s is None:
                        first_text_s = time.monotonic() - decode_started
                    chunks.append(fragment)
            finished = decode_result["finished"] or time.monotonic()
            if not decode_result["ok"]:
                raise RuntimeError(f"decode failed for {row['id']}")
            hypothesis = "".join(chunks).strip()
            reference_tokens = words(row["reference"])
            hypothesis_tokens = words(hypothesis)
            edits = distance(reference_tokens, hypothesis_tokens)
            total_edits += edits
            total_reference_words += len(reference_tokens)
            exact += int(reference_tokens == hypothesis_tokens)
            results.append(
                {
                    "id": row["id"],
                    "reference": row["reference"],
                    "hypothesis": hypothesis,
                    "edits": edits,
                    "reference_words": len(reference_tokens),
                    "prefill_s": round(decode_started - prefill_started, 4),
                    "decode_s": round(finished - decode_started, 4),
                    "ttft_s": round(first_text_s or 0.0, 4),
                    "decode_after_first_s": round(
                        max(0.0, finished - decode_started - (first_text_s or 0.0)), 4
                    ),
                    "text_chunks": len(chunks),
                }
            )
            if index < 5 or (index + 1) % 16 == 0:
                print(
                    f"{index + 1}/{len(rows)} edits={edits} "
                    f"prefill={decode_started - prefill_started:.3f}s "
                    f"decode={finished - decode_started:.3f}s {hypothesis!r}",
                    flush=True,
                )
    finally:
        engine.close()

    score = {
        "utterances": len(results),
        "reference_words": total_reference_words,
        "word_edits": total_edits,
        "wer": total_edits / max(1, total_reference_words),
        "word_retention": max(0.0, 1.0 - total_edits / max(1, total_reference_words)),
        "exact_utterances": exact,
        "exact_ratio": exact / max(1, len(results)),
        "elapsed_s": round(time.monotonic() - started, 1),
    }
    report = {
        "format": "gemma-native-gguf-audio-information-v1",
        "architecture": {
            "graph": "MiniCPM_Whisper->native_linear2->Gemma_Q4_K_M",
            "transcript_runtime_handoff": False,
            "model": str(args.model.resolve()),
            "audio_projector": str(
                (args.model.parent / "audio/MiniCPM-o-4_5-audio-F16.gguf").resolve()
            ),
            "prompt": "Gemma native user(raw audio embeddings)->model",
            "temperature": 0.0,
            "model_load_s": round(model_load_s, 6),
        },
        "score": score,
        "rows": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(score, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
