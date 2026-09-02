#!/usr/bin/env python3
"""Run one WAV through native MiniCPM-o as an audio-input reference.

This is an evaluation tool, not part of the owned Gemma runtime.  It keeps the
audio neural: PCM -> MiniCPM audio tower/projector -> Qwen -> text, and applies
an ASR-only system instruction around the raw audio embedding span.
"""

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
DEFAULT_MODEL = Path.home() / "models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q8_0.gguf"
SYSTEM = (
    "You are an exact English speech transcription engine. Transcribe every "
    "spoken word verbatim. Output only the transcript, with no commentary."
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
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio", type=Path)
    source.add_argument(
        "--audio-dir", type=Path, help="evaluate sorted turn_*.wav files in one model process"
    )
    parser.add_argument("--reference-text", default="")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    for path in (args.audio or args.audio_dir, args.model):
        if not path.exists():
            raise FileNotFoundError(path)
    audio_paths = (
        [args.audio]
        if args.audio is not None
        else sorted(args.audio_dir.glob("turn_*.wav"))
    )
    if not audio_paths:
        raise FileNotFoundError(f"no turn_*.wav files in {args.audio_dir}")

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
    load_s = time.monotonic() - load_started
    if not (
        engine.lib._has_audio_prompt_parts
        and engine.lib._has_context_reset
        and engine.lib._has_decode_config
    ):
        engine.close()
        raise RuntimeError("native shim lacks prompt/reset/decode configuration ABI")

    prefix = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    engine.lib.omni_c_set_audio_prompt_parts(
        engine.ctx, prefix.encode(), suffix.encode(), 1
    )
    engine.lib.omni_c_configure_decode(
        engine.ctx, args.max_tokens, ctypes.c_float(0.0)
    )

    rows = []
    try:
        for index, audio_path in enumerate(audio_paths):
            engine.lib.omni_c_reset_context(engine.ctx)
            chunks: list[str] = []
            buffer = ctypes.create_string_buffer(4096)
            first_text_s = None
            decode_result = {"ok": False, "finished": None}
            if not engine.lib.omni_c_stream_prefill(engine.ctx, b"", 0):
                raise RuntimeError(f"system prefill failed for {audio_path.name}")
            prefill_started = time.monotonic()
            if not engine.lib.omni_c_stream_prefill(
                engine.ctx, str(audio_path.resolve()).encode(), 1
            ):
                raise RuntimeError(f"audio prefill failed for {audio_path.name}")
            decode_started = time.monotonic()

            def run_decode() -> None:
                decode_result["ok"] = bool(
                    engine.lib.omni_c_stream_decode(
                        engine.ctx, str(run_dir.resolve()).encode(), index
                    )
                )
                decode_result["finished"] = time.monotonic()

            worker = threading.Thread(target=run_decode)
            worker.start()
            while worker.is_alive():
                while engine.lib.omni_c_pop_text(engine.ctx, buffer, len(buffer)):
                    fragment = buffer.value.decode(errors="replace")
                    if not fragment.startswith("__"):
                        if first_text_s is None:
                            first_text_s = time.monotonic() - decode_started
                        chunks.append(fragment)
                time.sleep(0.001)
            worker.join()
            while engine.lib.omni_c_pop_text(engine.ctx, buffer, len(buffer)):
                fragment = buffer.value.decode(errors="replace")
                if not fragment.startswith("__"):
                    if first_text_s is None:
                        first_text_s = time.monotonic() - decode_started
                    chunks.append(fragment)
            if not decode_result["ok"]:
                raise RuntimeError(f"decode failed for {audio_path.name}")
            finished = decode_result["finished"] or time.monotonic()
            transcript = "".join(chunks).strip()
            rows.append(
                {
                    "index": index,
                    "audio": str(audio_path.resolve()),
                    "audio_prefill_s": round(decode_started - prefill_started, 6),
                    "decode_s": round(finished - decode_started, 6),
                    "ttft_s": round(first_text_s or 0.0, 6),
                    "transcript": transcript,
                }
            )
            print(f"MINICPM[{index:04d}] {transcript}", flush=True)
    finally:
        engine.close()

    transcript = " ".join(row["transcript"] for row in rows)
    reference_tokens = words(args.reference_text)
    hypothesis_tokens = words(transcript)
    edits = distance(reference_tokens, hypothesis_tokens) if reference_tokens else None
    report = {
        "format": "minicpm-native-audio-reference-v1",
        "architecture": "PCM->MiniCPM_Whisper->native_projector->Qwen->text",
        "transcript_runtime_handoff": False,
        "evaluation_only": True,
        "model": str(args.model.resolve()),
        "audio": [str(path.resolve()) for path in audio_paths],
        "prompt": SYSTEM,
        "load_s": round(load_s, 6),
        "audio_prefill_s": round(sum(row["audio_prefill_s"] for row in rows), 6),
        "decode_s": round(sum(row["decode_s"] for row in rows), 6),
        "ttft_median_s": round(
            sorted(row["ttft_s"] for row in rows)[len(rows) // 2], 6
        ),
        "transcript": transcript,
        "turns": rows,
        "reference": args.reference_text,
        "reference_words": len(reference_tokens),
        "word_edits": edits,
        "wer": edits / len(reference_tokens) if reference_tokens else None,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
