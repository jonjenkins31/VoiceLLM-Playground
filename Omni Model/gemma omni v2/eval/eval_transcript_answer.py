#!/usr/bin/env python3
"""End-to-end check: make Gemma emit BOTH the transcript and the answer.

    TRANSCRIPT: what is the capital of france?
    ANSWER: Paris.

Why both fields in one generation: they fail differently and the difference is
diagnostic.

    transcript right, answer right   the seam works, end to end
    transcript right, answer wrong   audio arrived; reasoning/prompt is at fault
    transcript wrong,  answer right  the model guessed from a prior — suspicious
    both wrong                       the seam is not carrying content

A parallel effort found transcript and answer are NOT interchangeable
objectives — their answer-distilled checkpoint scored 0/12 and simply repeated
the question. Asking for both at once shows which capability survived.

    python eval_transcript_answer.py --adapter <npz> --scale both
    python eval_transcript_answer.py --native      # Gemma's own tower (control)
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
import mlx_audio_streaming as mas                       # noqa: E402
import gemmaomni_adapter as ca                          # noqa: E402

# The EXACT dual-probe prompt from the parallel effort, copied verbatim rather
# than paraphrased. It moved an otherwise identical adapter from 0/12 to 9/12
# on spoken questions — the largest measured win in either repo, and it costs
# nothing at training time.
#
# Why it works: a transcript-trained adapter tends to PARROT the question. The
# direct probe scores 0/12 because that parroting lands in the answer slot. The
# scaffold gives the parrot a legitimate home on line 1, which frees line 2 to
# answer. Single generation pass — the transcript is a prefix the model
# conditions its own answer on, not a second call.
DUAL_SYSTEM = ("Listen to the spoken audio. Return exactly two lines. "
               "Line 1 must begin TRANSCRIPT: and contain the exact spoken "
               "words. Line 2 must begin ANSWER: and directly answer the "
               "spoken question. Do not repeat the question as the answer.")
# Their direct-probe control, kept so the 0/12 vs 9/12 gap is reproducible here.
DIRECT_SYSTEM = ("You are a voice assistant. Answer the spoken question "
                 "directly in one short sentence.")
INSTRUCTION = "\n\n" + DUAL_SYSTEM
# Dual output needs the larger budget they use (96 vs 48): two lines do not fit
# in a transcript-sized cap, and a truncated ANSWER scores as a miss.
DUAL_TOKENS, DIRECT_TOKENS = 96, 48


def find_clips(explicit: list[str] | None) -> list[Path]:
    if explicit:
        return [Path(p) for p in explicit]
    found = []
    q = sorted(ROOT.parent.glob("*/assets/question.wav"))
    found += q
    found += sorted(ROOT.glob("live_room_eval_*.wav"))[:1]
    return found


def retemplate(t, instruction: str) -> None:
    """Re-render the chat template with an instruction after the audio span.

    The runtime's default user turn is the bare audio marker — no task at all.
    Splitting on the marker keeps the audio where it was and puts the
    instruction in the suffix, so the model reads it AFTER hearing the clip.
    """
    rendered = t.tokenizer.apply_chat_template(
        [{"role": "user", "content": mas.AUDIO_MARKER + instruction}],
        tokenize=False, add_generation_prompt=True)
    prefix, suffix = rendered.split(mas.AUDIO_MARKER, 1)
    t.prefix_ids = t.tokenizer.encode(prefix, add_special_tokens=False)
    t.suffix_ids = t.tokenizer.encode(suffix, add_special_tokens=False)


def parse(text: str) -> tuple[str, str]:
    """Their exact regexes: TRANSCRIPT stops at the ANSWER line, ANSWER runs to
    the end. DOTALL matters — a wrapped transcript would otherwise truncate."""
    tr = re.search(r"TRANSCRIPT:\s*(.*?)(?:\n+ANSWER:|$)", text,
                   re.IGNORECASE | re.DOTALL)
    an = re.search(r"ANSWER:\s*(.*)", text, re.IGNORECASE | re.DOTALL)
    return (tr.group(1).strip() if tr else ""), (an.group(1).strip() if an else "")


def run_owned(adapter: Path | None, clips, scale: str, model_path, max_tokens):
    t = ca.CleanroomTranscriber(adapter, model_path=model_path,
                                max_tokens=max_tokens, suppress_thinking=True)
    t.prepare_worker()
    retemplate(t, INSTRUCTION)
    if scale == "raw":
        inner = t.adapter

        class Scaled:                      # cancel the runtime /sqrt(2560)
            def __call__(self, v):
                return inner(v) * math.sqrt(ca.OUT_DIM)
        t.adapter = Scaled()
    out = []
    for clip in clips:
        pcm, sr = sf.read(str(clip), dtype="float32")
        if pcm.ndim > 1:
            pcm = pcm[:, 0]
        if sr != mas.SAMPLE_RATE:
            idx = np.linspace(0, len(pcm) - 1,
                              int(len(pcm) * mas.SAMPLE_RATE / sr))
            pcm = pcm[idx.astype(int)].astype(np.float32)
        pcm = pcm[: mas.SAMPLE_RATE * 25]
        text, _ = t.transcribe(pcm)
        out.append((clip.name, text))
    return out


def run_native(clips, max_tokens):
    """Control: Gemma's own audio tower, same two-field request."""
    from native_runtime import GemmaOmniConfig
    from native_runtime import NativeGemmaEngine

    eng = NativeGemmaEngine(JaegerAgentOmniConfig(max_new_tokens=max_tokens))
    out = []
    for clip in clips:
        pcm, sr = sf.read(str(clip), dtype="float32")
        if pcm.ndim > 1:
            pcm = pcm[:, 0]
        if sr != mas.SAMPLE_RATE:
            idx = np.linspace(0, len(pcm) - 1,
                              int(len(pcm) * mas.SAMPLE_RATE / sr))
            pcm = pcm[idx.astype(int)].astype(np.float32)
        r = eng.infer(np.ascontiguousarray(pcm[: mas.SAMPLE_RATE * 25]),
                      mode="answer", instruction=INSTRUCTION.strip())
        out.append((clip.name, r.text))
    return out


def report(label: str, results) -> None:
    print(f"\n=== {label} ===")
    for name, text in results:
        tr, an = parse(text)
        if tr or an:
            print(f"  {name}")
            print(f"    TRANSCRIPT: {tr[:110]}")
            print(f"    ANSWER    : {an[:110]}")
        else:                              # model ignored the format
            print(f"  {name}  (unformatted) {text[:150]!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--clips", nargs="*", default=None)
    ap.add_argument("--scale", choices=("divided", "raw", "both"),
                    default="both")
    ap.add_argument("--model", default=None)
    ap.add_argument("--native", action="store_true",
                    help="also run Gemma's own tower as the control")
    ap.add_argument("--max-tokens", type=int, default=DUAL_TOKENS)
    ap.add_argument("--direct", action="store_true",
                    help="direct probe control (their 0/12 case)")
    args = ap.parse_args()

    if args.direct:
        globals()["INSTRUCTION"] = "\n\n" + DIRECT_SYSTEM
    clips = find_clips(args.clips)
    if not clips:
        raise SystemExit("no clips found; pass --clips a.wav b.wav")
    print(f"clips: {', '.join(c.name for c in clips)}")
    model_path = Path(args.model) if args.model else None

    if args.native:
        report("Gemma native audio tower (control)",
               run_native(clips, args.max_tokens))
    if args.adapter or not args.native:
        adapter = Path(args.adapter) if args.adapter else None
        modes = ("divided", "raw") if args.scale == "both" else (args.scale,)
        for mode in modes:
            report(f"owned seam — {adapter.name if adapter else 'FRESH'} "
                   f"[{mode} scale]",
                   run_owned(adapter, clips, mode, model_path, args.max_tokens))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
